"""Compare pairs of video.mp4 files after decoding (experiments/E12).

Runs in scorer.sif (decord; LPIPS as in lpips_videos.py) on one GPU through bin/crova-video; writes one JSON.

  bin/crova-video --gpu N --log X scorer crova.video.analyze.mp4_pairs --out X.json NAME=A.mp4:B.mp4 [...]

Per pair: mp4 byte equality, decoded 8-bit equality, fraction of 8-bit values differing, max and mean abs (levels),
PSNR, LPIPS (AlexNet v0.1, MIOpen off, deterministic), first differing frame.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from crova.video.analyze.lpips_videos import Metric  # noqa: E402
from crova.video.provenance import code_provenance  # noqa: E402


def decode(path: str) -> np.ndarray:
    import decord
    vr = decord.VideoReader(path)
    if len(vr) != 121:
        raise RuntimeError(f"{path} has {len(vr)} frames, expected 121")
    return vr.get_batch(list(range(len(vr)))).asnumpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("pairs", nargs="+", help="NAME=A.mp4:B.mp4")
    args = ap.parse_args()
    if args.out.exists():
        raise RuntimeError(f"{args.out} exists; move it aside first")
    m = Metric()
    rows = []
    for spec in args.pairs:
        name, ab = spec.split("=", 1)
        a, b = ab.split(":")
        ba, bb = Path(a).read_bytes(), Path(b).read_bytes()
        fa, fb = decode(a), decode(b)
        if fa.shape != fb.shape:
            raise RuntimeError(f"{name}: shape {fa.shape} vs {fb.shape}")
        d = np.abs(fa.astype(np.int16) - fb.astype(np.int16))
        diff_frames = np.nonzero(d.reshape(len(d), -1).max(axis=1))[0]
        row = {"name": name, "a": a, "b": b,
               "mp4_bytes_equal": ba == bb,
               "a_sha256": hashlib.sha256(ba).hexdigest(), "b_sha256": hashlib.sha256(bb).hexdigest(),
               "decoded_equal": bool(d.max() == 0),
               "uint8_differ_frac": float((d > 0).mean()), "max_levels": int(d.max()),
               "mean_abs_levels": float(d.mean()),
               "first_differing_frame": int(diff_frames[0]) if len(diff_frames) else None}
        row.update(m.pair(fa, fb))
        rows.append(row)
        print(json.dumps(row), flush=True)
    meta = {"script": "crova.video.analyze.mp4_pairs", **code_provenance()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "pairs": rows}, indent=2))


if __name__ == "__main__":
    main()
