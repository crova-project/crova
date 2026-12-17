"""Check that run folders hold the tensors their manifests describe (e.g. after copying NVIDIA runs to the AMD cluster).

Runs on the host (torch CPU). For every <run>/manifest.json under the given folders: the final latent, every kept
step latent and predicted clean latent (x0), and the float frames are hashed again and compared with the manifest
(final_latent_sha256, step_latent_sha256, pred_x0_sha256, frames_sha256); the 8-bit frames are rebuilt from the
float frames as crova.video.outputs.to_uint8 does and compared with frames_uint8_sha256. Exits 1 if any run fails or no
run is found; a run folder (<prompt>_s<seed>) without manifest.json also fails. video.mp4 is lossy and has no
manifest hash; copy checksums (sha256sum) cover it.

  PYTHONPATH=src python3 -m crova.video.analyze.verify_runs runs/nvidia-wan5b-pilot [--out X.json]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

from crova.video.provenance import sha256_tensor


def check(run: Path) -> tuple[list[str], int]:
    m = json.loads((run / "manifest.json").read_text())
    bad, n = [], 0

    def cmp(path: Path, want: str):
        nonlocal n
        n += 1
        if sha256_tensor(torch.load(path)) != want:
            bad.append(f"{path.relative_to(run)} differs from the manifest")

    if not (run / "final_latent.pt").exists():
        bad.append("final_latent.pt missing")
    else:
        cmp(run / "final_latent.pt", m["final_latent_sha256"])
    for sub, key in (("step_latents", "step_latent_sha256"), ("pred_x0", "pred_x0_sha256")):
        d = run / sub
        if not d.exists():
            continue
        files = sorted(d.glob("step_*.pt"))
        if len(files) != len(m[key]):
            bad.append(f"{sub}: {len(files)} files for {len(m[key])} hashes")
        for f in files:
            cmp(f, m[key][int(f.stem.split("_")[1])])
    if m.get("saved") == "full" and not (run / "step_latents").exists():
        bad.append("manifest says full but step_latents/ is missing")
    if m.get("pred_x0_saved") and not (run / "pred_x0").exists():
        bad.append("manifest says pred_x0 saved but pred_x0/ is missing")
    fr = run / "frames.npy"
    if m.get("saved") == "full" and not fr.exists():
        bad.append("manifest says full but frames.npy is missing")
    if fr.exists():
        n += 2
        a = np.load(fr)
        if hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() != m["frames_sha256"]:
            bad.append("frames.npy differs from the manifest")
        if hashlib.sha256(np.ascontiguousarray((a * 255).astype(np.uint8)).tobytes()).hexdigest() != m["frames_uint8_sha256"]:
            bad.append("8-bit frames rebuilt from frames.npy differ from the manifest")
    if not (run / "video.mp4").exists():
        bad.append("video.mp4 missing")
    return bad, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = {}
    for folder in args.folders:
        for d in sorted(folder.rglob("*_s*")):
            if d.is_dir() and re.fullmatch(r"p\d+_s\d+", d.name) and not (d / "manifest.json").exists():
                result[str(d)] = {"checked": 0, "problems": ["run folder without manifest.json (failed or partly copied)"]}
                print(f"FAIL {d}: no manifest.json", flush=True)
        for mf in sorted(folder.rglob("manifest.json")):
            bad, n = check(mf.parent)
            result[str(mf.parent)] = {"checked": n, "problems": bad}
            print(f"{'ok' if not bad else 'FAIL'} {mf.parent} ({n} hashes){'' if not bad else ': ' + '; '.join(bad)}",
                  flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
    failed = [k for k, v in result.items() if v["problems"]]
    print(f"{len(result)} runs, {len(failed)} failed")
    sys.exit(1 if failed or not result else 0)


if __name__ == "__main__":
    main()
