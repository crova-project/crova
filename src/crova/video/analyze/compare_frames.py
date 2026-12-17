"""Compare runs' outputs: hashes for every run, float and 8-bit frame statistics where frames are saved.

Runs on the host (numpy only); reads manifests and frames.npy, writes one JSON.

  python3 -m crova.video.analyze.compare_frames campaigns runs/A runs/B --out X.json
      every COND/RUN present in both: step-latent, final-latent, float- and 8-bit-frame hash equality;
      frame statistics for runs with frames.npy on both sides (E01)
  python3 -m crova.video.analyze.compare_frames pairs --out X.json DIR_A:DIR_B [DIR_A:DIR_B ...]
      frame statistics for each pair of run directories (frames.npy in each) (E02)

Frames are T x H x W x C float32 in [0, 1]; 8-bit frames are crova.video.outputs.to_uint8's truncation (frame * 255).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def to_uint8(frames: np.ndarray) -> np.ndarray:
    return (frames * 255).astype(np.uint8)  # same as crova.video.outputs.to_uint8


def frame_stats(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape or a.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError(f"frames differ in shape or dtype: {a.shape} {a.dtype} vs {b.shape} {b.dtype}")
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    mse = float((d ** 2).mean())
    ua, ub = to_uint8(a), to_uint8(b)
    du = np.abs(ua.astype(np.int16) - ub.astype(np.int16))
    per_frame = d.reshape(d.shape[0], -1).mean(axis=1)
    differing = np.flatnonzero(d.reshape(d.shape[0], -1).max(axis=1) > 0)
    return {
        "bit_equal": bool(np.array_equal(a.view(np.uint32), b.view(np.uint32))),
        "float_equal_frac": float((a.view(np.uint32) == b.view(np.uint32)).mean()),
        "max_abs": float(d.max()), "mean_abs": float(d.mean()),
        "psnr_db": float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse)),
        "uint8_equal": bool(np.array_equal(ua, ub)),
        "uint8_differ_frac": float((du > 0).mean()), "uint8_max_levels": int(du.max()),
        "first_differing_frame": int(differing[0]) if differing.size else None,
        "per_frame_mean_abs": per_frame.tolist(),
    }


def load_frames(run: Path) -> np.ndarray:
    frames = np.load(run / "frames.npy")
    return frames


def manifest(run: Path) -> dict:
    for name in ("manifest.json", "decode_manifest.json"):
        if (run / name).exists():
            return json.loads((run / name).read_text())
    raise FileNotFoundError(f"no manifest in {run}")


def cmd_campaigns(a_root: Path, b_root: Path) -> dict:
    rows = []
    for ma in sorted(a_root.glob("*/*/manifest.json")):
        run = ma.parent.relative_to(a_root)
        mb = b_root / run / "manifest.json"
        if not mb.exists():
            continue
        A, B = json.loads(ma.read_text()), json.loads(mb.read_text())
        row = {
            "run": str(run),
            "step_latents_equal": A["step_latent_sha256"] == B["step_latent_sha256"],
            "first_differing_step": next((i for i, (x, y) in enumerate(zip(A["step_latent_sha256"],
                                          B["step_latent_sha256"])) if x != y), None),
            "final_latent_equal": A["final_latent_sha256"] == B["final_latent_sha256"],
            "frames_equal": A["frames_sha256"] == B["frames_sha256"],
            "frames_uint8_equal": A["frames_uint8_sha256"] == B["frames_uint8_sha256"],
        }
        if (ma.parent / "frames.npy").exists() and (b_root / run / "frames.npy").exists():
            s = frame_stats(load_frames(ma.parent), load_frames(b_root / run))
            s.pop("per_frame_mean_abs")
            row["frames"] = s
        rows.append(row)
    summary = {}
    for cond in sorted({r["run"].split("/")[0] for r in rows}):
        rs = [r for r in rows if r["run"].startswith(cond + "/")]
        full = [r["frames"] for r in rs if "frames" in r]
        summary[cond] = {
            "runs": len(rs),
            "final_latent_equal": sum(r["final_latent_equal"] for r in rs),
            "step_latents_equal": sum(r["step_latents_equal"] for r in rs),
            "frames_equal": sum(r["frames_equal"] for r in rs),
            "frames_uint8_equal": sum(r["frames_uint8_equal"] for r in rs),
            "full_runs": len(full),
            "max_abs_max": max((f["max_abs"] for f in full), default=None),
            "uint8_differ_frac_max": max((f["uint8_differ_frac"] for f in full), default=None),
            "uint8_max_levels_max": max((f["uint8_max_levels"] for f in full), default=None),
            "frame0_equal_all": all(f["first_differing_frame"] != 0 for f in full) if full else None,
        }
    return {"a": str(a_root), "b": str(b_root), "summary": summary, "runs": rows}


def cmd_pairs(pairs: list[str]) -> dict:
    rows = []
    for p in pairs:
        a, _, b = p.partition(":")
        fa, fb = load_frames(Path(a)), load_frames(Path(b))
        row = {"a": a, "b": b, **frame_stats(fa, fb),
               "a_sha256": hashlib.sha256(np.ascontiguousarray(fa).tobytes()).hexdigest(),
               "b_sha256": hashlib.sha256(np.ascontiguousarray(fb).tobytes()).hexdigest()}
        rows.append(row)
    return {"pairs": rows}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("campaigns")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("pairs")
    p.add_argument("pairs", nargs="+", help="DIR_A:DIR_B")
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = cmd_campaigns(args.a, args.b) if args.command == "campaigns" else cmd_pairs(args.pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result.get("summary", [{k: v for k, v in r.items() if k != "per_frame_mean_abs"}
                                             for r in result.get("pairs", [])]), indent=2))


if __name__ == "__main__":
    main()
