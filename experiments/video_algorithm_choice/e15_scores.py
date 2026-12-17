"""Score change from a decoder-only change with lossless encoding (experiments/E15). Host, stdlib only.

  python3 experiments/video_algorithm_choice/e15_scores.py --out X.json

Per prompt (48, seed 1001), scores of lossless (-qp 0) encodes: ll-reenc (v1's frames), ll-tool (E02 C's rule decode of
the same latent), ll-v2 (v2's frames). Primary: median |s_ll-tool - s_ll-reenc| / seed SD (E04 v1, 4 seeds, sample SD)
with a bootstrap CI over prompts. Secondary: |s_ll-v2 - s_ll-reenc| against the lossy |s_v2 - s_v1| (E04); |s_ll-reenc -
s_v1| (same frames, lossless vs lossy encode); |s_ll-v2 - s_ll-tool| (denoiser-only: both rule decodes); paired
|lossy v1-v2| - |lossless v1-v2| with a bootstrap CI; the lossy decoder-only |d_tool| from E12 on the same prompts. With
mp4_pairs.json present: decoded-mp4 metrics per prompt. Fails on any missing prompt or video order mismatch.
"""
import argparse
import json
import statistics
from pathlib import Path

from e12_scores import E04, boot_median, overall, videos

E12 = Path("runs/e12-scorer-sensitivity")
E15 = Path("runs/e15-lossless")
KEYS = ("uint8_differ_frac", "max_levels", "mean_abs_levels", "psnr_db", "lpips")


def summary(xs):
    return {"median": statistics.median(xs), "ci95": boot_median(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    mp = E15 / "mp4_pairs.json"
    pairs = {q["name"]: q for q in json.loads(mp.read_text())["pairs"]} if mp.exists() else {}
    rows = []
    for i in range(48):
        p = f"p{i:03d}"
        v1f, v2f, ef = (E04 / "wan5b-bridge-v1/diffusers-bf16" / f"{p}.json",
                        E04 / "wan5b-bridge-v2/diffusers-bf16" / f"{p}.json", E15 / "scores" / f"{p}.json")
        for f in (v1f, v2f):
            if not videos(f)[0].endswith(f"{p}_s1001/video.mp4"):
                raise RuntimeError(f"{p}: {f} first video is not seed 1001")
        ev = videos(ef)
        if [v.split("/")[-3] for v in ev] != ["ll-reenc", "ll-tool", "ll-v2"] or not all(f"/{p}_s1001/" in v for v in ev):
            raise RuntimeError(f"{p}: E15 video order {ev}")
        v1, v2 = overall(v1f), overall(v2f)
        llr, llt, llv2 = overall(ef)
        s_tool_lossy = overall(E12 / "scores" / f"{p}.json")[1]
        sd = statistics.stdev(v1)
        r = {"prompt": p, "seed_sd_v1": sd, "s_v1": v1[0], "s_v2": v2[0], "s_ll_reenc": llr, "s_ll_tool": llt,
             "s_ll_v2": llv2, "d_ll_tool": llt - llr, "d_ll_v1v2": llv2 - llr, "d_ll_v2_tool": llv2 - llt, "d_lossy_v1v2": v2[0] - v1[0],
             "d_lossy_tool": s_tool_lossy - v1[0], "d_encode": llr - v1[0]}
        for name in ("lltool", "llv2", "lossy"):
            if f"{name}_{p}" in pairs:
                r[f"mp4_{name}"] = {k: pairs[f"{name}_{p}"][k] for k in KEYS}
        rows.append(r)
    res = {"prompts": len(rows), "ll_tool_equal": sum(r["d_ll_tool"] == 0 for r in rows)}
    for k in ("d_ll_tool", "d_lossy_tool", "d_ll_v1v2", "d_ll_v2_tool", "d_lossy_v1v2", "d_encode"):
        res[f"abs_{k}"] = summary([abs(r[k]) for r in rows])
        res[f"abs_{k}_over_seed_sd"] = summary([abs(r[k]) / r["seed_sd_v1"] for r in rows])
    res["ll_over_lossy_v1v2_median_ratio"] = statistics.median(abs(r["d_ll_v1v2"]) / abs(r["d_lossy_v1v2"])
                                                               for r in rows if r["d_lossy_v1v2"] != 0)
    diffs = [abs(r["d_lossy_v1v2"]) - abs(r["d_ll_v1v2"]) for r in rows]  # paired over prompts
    res["paired_lossy_minus_ll_v1v2"] = {"mean": statistics.mean(diffs), "median": statistics.median(diffs),
                                         "median_ci95": boot_median(diffs)}
    for name in ("lltool", "llv2", "lossy"):
        if all(f"mp4_{name}" in r for r in rows):
            res[f"mp4_{name}_differ_frac_median"] = statistics.median(r[f"mp4_{name}"]["uint8_differ_frac"] for r in rows)
            res[f"mp4_{name}_lpips_median"] = statistics.median(r[f"mp4_{name}"]["lpips"] for r in rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": res, "prompts": rows}, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
