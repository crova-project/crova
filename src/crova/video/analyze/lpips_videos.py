"""LPIPS, PSNR and SSIM between Wan videos: algorithm selection, seed spread and bridges (experiments/E08).

Runs in scorer.sif (torchvision, decord) on one GPU through bin/crova-video; writes one JSON, no frames.

  bin/crova-video --gpu 7 --log X scorer crova.video.analyze.lpips_videos --prompt-list P.json --out X.json [--prompts p000 ...]

P.json: the prompts of configs/prompts/vbench48_v1.toml as a JSON list (scorer.sif has Python 3.10, no tomllib);
experiments/jobs/e08.sh writes it.

Per prompt, from the 8-bit frames of video.mp4 (what a scorer sees), all 121 frames, all 4 seeds:
  alg       v1 vs v2 diffusers-bf16, same seed                         (4 pairs)
  seed_v2   v2 diffusers-bf16, seed pairs                              (6)   -> r_lpips = mean alg / mean seed_v2
  seed_v1   v1 diffusers-bf16, seed pairs                              (6)
  bridge_*  v1 diffusers-bf16 vs v1 fastvideo-{controlled,shipped}     (4 each) -> / mean seed_v1
Calibration on seed 1001 (float frames kept): the alg pair from in-pipeline float frames (r_float_s1001 = that /
the mp4 seed spread), and each float video against its own mp4 (the H.264 encoding floor; a prompt whose mp4 alg
LPIPS is under 2x its floor is marked unresolved). Scale-free: per prompt, how many of the 4 alg pairs reach the
smallest of the 6 seed-pair LPIPS values. LPIPS: AlexNet, v0.1, inputs in [-1, 1], mean over frames.
"""
import argparse
import hashlib
import json
import statistics
import sys
import types
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]  # src/crova/video/analyze/ -> repository root
LP = REPO / "third_party/PerceptualSimilarity"
from crova.video.analyze.divergence import boot_median, ssim_lum  # noqa: E402

# lpips/__init__.py imports scipy and skimage (absent here) for helpers we do not use; load only the model module.
pkg = types.ModuleType("lpips")
pkg.__path__ = [str(LP / "lpips")]
pkg.normalize_tensor = lambda x, eps=1e-10: x / (torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True)) + eps)
sys.modules["lpips"] = pkg
torch.hub.set_dir(str(REPO / "third_party/torch_hub"))
from lpips.lpips import LPIPS  # noqa: E402

V1, V2 = REPO / "runs/wan5b-bridge-v1", REPO / "runs/wan5b-bridge-v2"
SEEDS = [1001, 1002, 1003, 1004]
D = "diffusers-bf16"


def mp4(root, cond, p, s) -> np.ndarray:
    import decord
    vr = decord.VideoReader(str(root / cond / f"{p}_s{s}" / "video.mp4"))
    if len(vr) != 121:
        raise RuntimeError(f"{root.name}/{cond}/{p}_s{s}/video.mp4 has {len(vr)} frames, expected 121")
    return vr.get_batch(list(range(len(vr)))).asnumpy()  # T H W 3 uint8


def to01(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 255.0 if x.dtype == np.uint8 else x.astype(np.float32)


class Metric:
    def __init__(self):
        # scorer.sif's MIOpen (ROCm 6.0) fails to load a runtime-compiled kernel for AlexNet's convolutions
        # ("Failed creating module ... shared object initialization failed", E08 smoke); LPIPS therefore runs
        # PyTorch's own convolution, without MIOpen. Recorded in meta.
        torch.backends.cudnn.enabled = False
        # Without this the repeat check failed (E08 smoke2): PyTorch then disallows rocBLAS atomics in the GEMMs.
        torch.use_deterministic_algorithms(True)
        self.net = LPIPS(net="alex", version="0.1", verbose=False).cuda().eval()

    @torch.no_grad()
    def lpips(self, a: np.ndarray, b: np.ndarray, chunk=11) -> float:
        vals = []
        for i in range(0, len(a), chunk):
            x = torch.from_numpy(to01(a[i:i + chunk])).permute(0, 3, 1, 2).cuda() * 2 - 1
            y = torch.from_numpy(to01(b[i:i + chunk])).permute(0, 3, 1, 2).cuda() * 2 - 1
            vals.append(self.net(x, y).flatten().double().cpu())
        return float(torch.cat(vals).mean())

    def pair(self, a, b) -> dict:
        if a.shape != b.shape:
            raise RuntimeError(f"shape mismatch {a.shape} vs {b.shape}")
        fa, fb = to01(a), to01(b)
        mse = float(((fa.astype(np.float64) - fb) ** 2).mean())
        return {"lpips": self.lpips(a, b), "psnr_db": 10 * np.log10(1 / mse) if mse else float("inf"),
                "ssim_lum4": ssim_lum(fa, fb)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt-list", type=Path, required=True)
    ap.add_argument("--prompts", nargs="*")
    args = ap.parse_args()
    if args.out.exists():
        raise RuntimeError(f"{args.out} exists; move it aside first")
    prompts = json.loads(args.prompt_list.read_text())
    if args.prompts:
        prompts = [p for p in prompts if p["id"] in args.prompts]
    m = Metric()
    rows = []
    for pr in prompts:
        p = pr["id"]
        v1 = {s: mp4(V1, D, p, s) for s in SEEDS}
        v2 = {s: mp4(V2, D, p, s) for s in SEEDS}
        row = {"prompt": p, "category": pr.get("category"),
               "alg": [m.pair(v1[s], v2[s]) for s in SEEDS],
               "seed_v2": [m.pair(v2[i], v2[j]) for i, j in combinations(SEEDS, 2)],
               "seed_v1": [m.pair(v1[i], v1[j]) for i, j in combinations(SEEDS, 2)]}
        for b in ("fastvideo-controlled", "fastvideo-shipped"):
            row[f"bridge_{b}"] = [m.pair(v1[s], mp4(V1, b, p, s)) for s in SEEDS]
        f1 = np.load(V1 / D / f"{p}_s1001" / "frames.npy")
        f2 = np.load(V2 / D / f"{p}_s1001" / "frames.npy")
        row["calib_s1001"] = {"alg_float": m.pair(f1, f2), "alg_mp4": row["alg"][0],
                              "encode_floor_v1": m.pair(f1, v1[1001]), "encode_floor_v2": m.pair(f2, v2[1001])}
        floor = max(row["calib_s1001"]["encode_floor_v1"]["lpips"], row["calib_s1001"]["encode_floor_v2"]["lpips"])
        row["mp4_unresolved"] = row["alg"][0]["lpips"] < 2 * floor
        row["mp4_over_float_s1001"] = row["alg"][0]["lpips"] / row["calib_s1001"]["alg_float"]["lpips"]
        # Scale-free: how many of the 4 alg pairs are at least as different as the closest of the 6 seed pairs.
        min_seed = min(x["lpips"] for x in row["seed_v2"])
        row["alg_ge_min_seed_count"] = sum(x["lpips"] >= min_seed for x in row["alg"])
        if p == prompts[0]["id"]:  # GPU LPIPS determinism only (frames already decoded)
            rep = m.lpips(v1[1001], v2[1001])
            row["repeat_identical"] = rep == row["alg"][0]["lpips"]
            row["repeat_value"] = rep
        mean = lambda xs, k="lpips": statistics.mean(x[k] for x in xs)
        row["r_lpips"] = mean(row["alg"]) / mean(row["seed_v2"])
        row["r_float_s1001"] = row["calib_s1001"]["alg_float"]["lpips"] / mean(row["seed_v2"])
        for b in ("fastvideo-controlled", "fastvideo-shipped"):
            row[f"r_lpips_bridge_{b}"] = mean(row[f"bridge_{b}"]) / mean(row["seed_v1"])
        row["motion_v2_s1001"] = float(np.abs(np.diff(v2[1001].astype(np.float32) / 255, axis=0)).mean())
        rows.append(row)
        print(p, round(row["r_lpips"], 3), round(mean(row["alg"]), 4), round(mean(row["seed_v2"]), 4), flush=True)
    rs = [r["r_lpips"] for r in rows]
    med = statistics.median
    rank = lambda xs: [sorted(xs).index(x) for x in xs]
    lat = {}
    lat_file = REPO / "runs/analysis/2026-10-18/e05_latent.json"
    if lat_file.exists():
        lat = {r["prompt"]: r["r"] for r in json.loads(lat_file.read_text())["prompts"]}
    summary = {
        "prompts": len(rows), "r_lpips_median": med(rs), "r_lpips_median_ci95": boot_median(rs) if len(rs) > 1 else None,
        "frac_r_lpips_gt_0.8": sum(r > 0.8 for r in rs) / len(rs),
        "r_lpips_bridge_controlled_median": med(r["r_lpips_bridge_fastvideo-controlled"] for r in rows),
        "r_lpips_bridge_shipped_median": med(r["r_lpips_bridge_fastvideo-shipped"] for r in rows),
        "lpips_median": {k: med(statistics.mean(x["lpips"] for x in r[k]) for r in rows)
                         for k in ("alg", "seed_v2", "seed_v1", "bridge_fastvideo-controlled", "bridge_fastvideo-shipped")},
        "psnr_median": {k: med(statistics.mean(x["psnr_db"] for x in r[k]) for r in rows)
                        for k in ("alg", "seed_v2", "bridge_fastvideo-controlled")},
        "calib_lpips_alg_float_median": med(r["calib_s1001"]["alg_float"]["lpips"] for r in rows),
        "calib_lpips_alg_mp4_median": med(r["calib_s1001"]["alg_mp4"]["lpips"] for r in rows),
        "calib_lpips_encode_floor_v1_median": med(r["calib_s1001"]["encode_floor_v1"]["lpips"] for r in rows),
        "calib_lpips_encode_floor_v2_median": med(r["calib_s1001"]["encode_floor_v2"]["lpips"] for r in rows),
        "mp4_over_float_s1001_median": med(r["mp4_over_float_s1001"] for r in rows),
        "frac_mp4_unresolved": sum(r["mp4_unresolved"] for r in rows) / len(rows),
        "r_float_s1001_median": med(r["r_float_s1001"] for r in rows),
        "r_float_s1001_median_ci95": boot_median([r["r_float_s1001"] for r in rows]) if len(rows) > 1 else None,
        "frac_prompts_any_alg_ge_min_seed": sum(r["alg_ge_min_seed_count"] > 0 for r in rows) / len(rows),
        "frac_prompts_all_alg_ge_min_seed": sum(r["alg_ge_min_seed_count"] == 4 for r in rows) / len(rows),
    }
    if len(rows) > 2:
        fl = [r["calib_s1001"]["alg_float"]["lpips"] for r in rows]
        mp = [r["calib_s1001"]["alg_mp4"]["lpips"] for r in rows]
        summary["calib_spearman_float_vs_mp4"] = float(np.corrcoef(rank(fl), rank(mp))[0, 1])
        summary["spearman_r_lpips_vs_motion"] = float(np.corrcoef(rank(rs), rank([r["motion_v2_s1001"] for r in rows]))[0, 1])
        if all(r["prompt"] in lat for r in rows):
            lr = [lat[r["prompt"]] for r in rows]
            summary["r_latent_median"] = med(lr)
            summary["spearman_r_lpips_vs_r_latent"] = float(np.corrcoef(rank(rs), rank(lr))[0, 1])
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["r_lpips"])
    summary["r_lpips_median_by_category"] = {k: med(v) for k, v in sorted(by_cat.items(), key=str)}
    from crova.video.provenance import code_provenance, kernel_selection
    meta = {"script": "crova.video.analyze.lpips_videos", **code_provenance(), **kernel_selection(),
            "lpips_commit": (LP / ".upstream_commit").read_text().strip(), "lpips_net": "alex", "lpips_version": "0.1",
            "alex_lin_sha256": hashlib.sha256((LP / "lpips/weights/v0.1/alex.pth").read_bytes()).hexdigest(),
            "lpips_py_sha256": hashlib.sha256((LP / "lpips/lpips.py").read_bytes()).hexdigest(),
            "pretrained_networks_py_sha256": hashlib.sha256((LP / "lpips/pretrained_networks.py").read_bytes()).hexdigest(),
            "alexnet_sha256": hashlib.sha256((REPO / "third_party/torch_hub/checkpoints/alexnet-owt-7be5be79.pth").read_bytes()).hexdigest(),
            "torchvision": __import__("torchvision").__version__, "decord": __import__("decord").__version__,
            "lpips_conv": "pytorch native (torch.backends.cudnn.enabled=False, no MIOpen)",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "summary": summary, "prompts": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
