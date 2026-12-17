"""Score change from a decoder-only change, against E04's scales (experiments/E12). Host, stdlib only.

  python3 experiments/video_algorithm_choice/e12_scores.py --out X.json

Per prompt (48, seed 1001): s_v1 = E04's v1 score of v1's video.mp4; s_reenc, s_tool = E12's scores of the
re-encoded v1 frames (control) and of E02 C's rule decode of the same latent. Reported: |s_tool - s_v1| against
|v2 - v1| (E04, seed 1001) and the within-prompt seed SD (E04 v1, 4 seeds); GRPO advantage signs and the best of 4
recomputed with s_tool in place of s_v1 (1 of 4 seeds re-decoded: understates decoding all 4 differently). E11 context:
the switch arm's |score - v1| on the same 7 seed-1001 prompts, in the same units. With mp4_pairs.json present: decoded-mp4
metrics per prompt and Spearman(|d_tool|, mp4 differing fraction). Fails on any missing prompt or video order mismatch.
"""
import argparse
import json
import random
import statistics
from pathlib import Path

E04 = Path("runs/e04-selection")
E12 = Path("runs/e12-scorer-sensitivity")


def overall(f: Path) -> list:
    return [r["normalized"]["Overall"] for r in json.loads(f.read_text())["results"]]


def videos(f: Path) -> list:
    return [r["video"] for r in json.loads(f.read_text())["results"]]


def boot_median(xs, n=2000, seed=0):
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choice(xs) for _ in xs) for _ in range(n))
    return [meds[int(0.025 * n)], meds[int(0.975 * n) - 1]]


def signs(xs):
    m = statistics.mean(xs)
    return [(x > m) - (x < m) for x in xs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for i in range(48):
        p = f"p{i:03d}"
        v1f, v2f, ef = (E04 / "wan5b-bridge-v1/diffusers-bf16" / f"{p}.json",
                        E04 / "wan5b-bridge-v2/diffusers-bf16" / f"{p}.json", E12 / "scores" / f"{p}.json")
        for f in (v1f, v2f):
            if not videos(f)[0].endswith(f"{p}_s1001/video.mp4"):
                raise RuntimeError(f"{p}: {f} first video is not seed 1001")
        ev = videos(ef)
        if not (ev[0].endswith(f"reenc/{p}_s1001/video.mp4") and ev[1].endswith(f"tool/{p}_s1001/video.mp4")):
            raise RuntimeError(f"{p}: E12 video order {ev}")
        v1, v2 = overall(v1f), overall(v2f)
        s_reenc, s_tool = overall(ef)
        swapped = [s_tool] + v1[1:]
        rows.append({"prompt": p, "s_v1": v1[0], "s_reenc": s_reenc, "s_tool": s_tool,
                     "d_tool": s_tool - v1[0], "d_reenc": s_reenc - v1[0], "d_v1v2": v2[0] - v1[0],
                     "seed_sd_v1": statistics.stdev(v1),
                     "sign_flips": sum(a != b for a, b in zip(signs(v1), signs(swapped))),
                     "top1_changed": max(range(4), key=lambda k: v1[k]) != max(range(4), key=lambda k: swapped[k])})
    pairs = {}
    mp = E12 / "mp4_pairs.json"
    if mp.exists():
        pairs = {q["name"]: q for q in json.loads(mp.read_text())["pairs"]}
        for r in rows:
            q = pairs[f"tool_{r['prompt']}"]
            r["mp4_tool"] = {k: q[k] for k in ("uint8_differ_frac", "max_levels", "mean_abs_levels", "psnr_db", "lpips")}
    e11 = []
    for p in ["p000", "p006", "p014", "p019", "p025", "p030", "p036"]:
        sw = overall(Path("runs/e11-selection16/scores/switch") / f"{p}.json")[0]
        v1 = overall(E04 / "wan5b-bridge-v1/diffusers-bf16" / f"{p}.json")
        e = {"prompt": p, "abs_d_switch": abs(sw - v1[0]), "abs_d_switch_over_seed_sd": abs(sw - v1[0]) / statistics.stdev(v1)}
        q = pairs.get(f"e11switch_{p}_s1001")
        if q:
            e["mp4_switch"] = {k: q[k] for k in ("uint8_differ_frac", "max_levels", "mean_abs_levels", "psnr_db", "lpips")}
        e11.append(e)
    dt = [abs(r["d_tool"]) for r in rows]
    dv = [abs(r["d_v1v2"]) for r in rows]
    rt = [abs(r["d_tool"]) / r["seed_sd_v1"] for r in rows]
    summary = {
        "prompts": len(rows),
        "reenc_equal_v1": sum(r["d_reenc"] == 0 for r in rows),
        "tool_equal_v1": sum(r["d_tool"] == 0 for r in rows),
        "abs_d_tool_median": statistics.median(dt), "abs_d_tool_median_ci95": boot_median(dt),
        "abs_d_v1v2_median_s1001": statistics.median(dv),
        "abs_d_tool_over_seed_sd_median": statistics.median(rt), "abs_d_tool_over_seed_sd_ci95": boot_median(rt),
        "sign_flips": sum(r["sign_flips"] for r in rows), "sign_flip_videos": 4 * len(rows),
        "top1_changed": sum(r["top1_changed"] for r in rows),
        "e11_switch_abs_d_median_s1001": statistics.median(e["abs_d_switch"] for e in e11),
        "e11_switch_abs_d_over_seed_sd_median_s1001": statistics.median(e["abs_d_switch_over_seed_sd"] for e in e11),
        "e12_on_e11_prompts_abs_d_over_seed_sd_median": statistics.median(
            abs(r["d_tool"]) / r["seed_sd_v1"] for r in rows if r["prompt"] in {e["prompt"] for e in e11}),
    }
    if pairs:
        rank = lambda xs: [sorted(xs).index(x) for x in xs]
        fr = [r["mp4_tool"]["uint8_differ_frac"] for r in rows]
        a, b = rank(dt), rank(fr)
        ma, mb = statistics.mean(a), statistics.mean(b)
        cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        summary["spearman_abs_d_tool_vs_mp4_differ_frac"] = cov / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
        summary["mp4_tool_differ_frac_median"] = statistics.median(fr)
        summary["mp4_tool_lpips_median"] = statistics.median(r["mp4_tool"]["lpips"] for r in rows)
        summary["mp4_reenc_decoded_equal"] = sum(pairs[f"reenc_{r['prompt']}"]["decoded_equal"] for r in rows)
        summary["mp4_e11switch_differ_frac_median"] = statistics.median(
            q["uint8_differ_frac"] for n, q in pairs.items() if n.startswith("e11switch_"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "prompts": rows, "e11_switch_s1001": e11}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
