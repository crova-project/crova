"""Score videos with VBench 0.1.5's prompt-independent quality dimensions (outcome family, ADR 0019).

Runs in containers/vbench.sif through bin/crova-video. VBench's custom-input mode in local mode: every weight comes from
--cache (set as VBENCH_CACHE_DIR before vbench is imported, since bin/crova-video passes a clean environment; made by
containers/fetch_vbench_models.sh, whose SHA256SUMS hash is recorded), nothing is downloaded.
The given videos are linked into a temporary folder as NAME.mp4 (VBench reads one folder); per-video scores are
written with the video's own path and SHA-256. MIOpen is off for VBench's models (torch.backends.cudnn.enabled =
False, PyTorch's own convolution kernels; recorded): in this image's ROCm 6.0 MIOpen the kernel compiled for DINO's
patch convolution fails to load on the MI210 ("shared object initialization failed", E26 smoke, 2026-10-21).

  bin/crova-video --gpu N --log X vbench crova.video.score.vbench_quality --videos A/video.mp4 ... --names a ... \
      --dims subject_consistency imaging_quality motion_smoothness temporal_flickering --out X.json
"""
import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--dims", nargs="+", required=True)
    ap.add_argument("--cache", type=Path, required=True, help="folder made by containers/fetch_vbench_models.sh")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not (args.cache / "SHA256SUMS").exists():
        raise SystemExit(f"{args.cache} is not a cache made by containers/fetch_vbench_models.sh")
    os.environ["VBENCH_CACHE_DIR"] = str(args.cache)
    os.environ["TORCH_HOME"] = str(args.cache / "torch")  # DINO's hubconf loads its weights from torch.hub's folder
    if len(args.names) != len(args.videos) or len(set(args.names)) != len(args.names):
        raise ValueError("--names must give one distinct name per video")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    import torch
    torch.backends.cudnn.enabled = False
    import vbench
    from vbench import VBench

    from crova.video.provenance import code_provenance

    by_name = {}
    with tempfile.TemporaryDirectory() as tmp:
        vids, res_dir = Path(tmp) / "videos", Path(tmp) / "results"
        vids.mkdir()
        for v, n in zip(args.videos, args.names):
            os.symlink(v.resolve(), vids / f"{n}.mp4")
        bench = VBench("cuda", None, str(res_dir))
        bench.evaluate(videos_path=str(vids), name="run", dimension_list=args.dims, local=True, mode="custom_input")
        raw = json.loads((res_dir / "run_eval_results.json").read_text())
    for dim in args.dims:
        mean, per_video = raw[dim]
        for r in per_video:
            n = Path(r["video_path"]).stem
            by_name.setdefault(n, {})[dim] = r["video_results"]
    missing = [n for n in args.names if set(by_name.get(n, {})) != set(args.dims)]
    if missing:
        raise RuntimeError(f"no score for {missing}")
    out = {"script": "crova.video.score.vbench_quality", **code_provenance(), "vbench": vbench.__version__ if hasattr(vbench, "__version__") else "0.1.5",
           "dims": args.dims, "miopen_enabled": torch.backends.cudnn.enabled, "cache": str(args.cache), "cache_sha256sums_sha256": sha(args.cache / "SHA256SUMS"),
           "results": [{"name": n, "video": str(v), "video_sha256": sha(v), "scores": by_name[n]}
                       for v, n in zip(args.videos, args.names)],
           "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "hip": torch.version.hip,
           "python": platform.python_version()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("git_commit", "git_dirty", "dims")}))


if __name__ == "__main__":
    main()
