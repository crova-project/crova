"""Compare a run's step-latent hashes with reference runs (experiments/E06, E07, E10).

  python3 -m crova.video.analyze.step_hashes RUN --ref v1=REF_RUN_DIR --ref v2=REF_RUN_DIR [...] [--out X.json]

RUN is a run directory (its manifest.json) or a --hash-steps JSON from crova.video.checks.miopen_mode (written
during the run, so it exists even when the decoder failed). Each REF is a run directory with manifest.json.
Reports, per reference, the number of equal steps and the first differing step.
"""
import argparse
import json
from pathlib import Path


def steps(p: Path) -> dict:
    m = json.loads((p / "manifest.json" if p.is_dir() else p).read_text())
    out = {"step_latent_sha256": m["step_latent_sha256"]}
    for k in ("frames_uint8_sha256", "frames_sha256"):
        if k in m:
            out[k] = m[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--ref", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    run = steps(a.run)
    res = {"run": str(a.run), "steps": len(run["step_latent_sha256"]), "refs": {}}
    for r in a.ref:
        name, _, d = r.partition("=")
        ref = steps(Path(d))
        pairs = list(zip(run["step_latent_sha256"], ref["step_latent_sha256"]))
        diff = [i for i, (x, y) in enumerate(pairs) if x != y]
        res["refs"][name] = {"dir": d, "equal_steps": len(pairs) - len(diff), "compared": len(pairs),
                             "first_differing_step": diff[0] if diff else None,
                             "final_equal": len(run["step_latent_sha256"]) == len(ref["step_latent_sha256"]) and not diff,
                             **{f"{k}_equal": run[k] == ref[k] for k in ("frames_uint8_sha256", "frames_sha256")
                                if k in run and k in ref}}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
