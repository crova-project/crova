"""Expand a video campaign config into bin/crova-video runs and execute them.

Runs on the host (standard library and PyYAML); every run itself goes through bin/crova-video.

  crova video-campaign plan  --config experiments/X/configs/Y.yaml             # list runs and their state
  crova video-campaign noise --config experiments/X/configs/Y.yaml --gpu 0     # make missing saved noise
  crova video-campaign run   --config experiments/X/configs/Y.yaml --gpus 0-7 [--only COND/PID_sSEED ...] [--shard K/N]
                                                                      [--move-failed]

(also `python -m crova.video.campaign ...` with src/ on PYTHONPATH). A campaign has no --set: the file is frozen into
runs/<campaign>/campaign.yaml on first launch, so the file itself must be the whole configuration.

--shard K/N runs only the runs whose position in the full run list is K modulo N (K = 0..N-1), so N drivers (e.g.
one per Slurm allocation, sharing the filesystem) never start the same run.

A run is done when its manifest.json exists. A run directory without a manifest is a failed run: the driver stops
and names it rather than overwriting or skipping it. With --move-failed (for a job resumed after preemption, whose
interrupted run left such a directory), the driver first moves every unfinished run's directory and logs of this
selection to runs/<campaign>/_interrupted/<UTC time>/ and logs/_interrupted/<UTC time>/, prints each move, and runs
them again; nothing is deleted. On first launch the driver
writes runs/<campaign>/campaign.yaml (a copy of the config and prompt set) and
refuses to continue if a later config differs from it.

Optional config keys (absent in the AMD campaigns, whose behaviour is unchanged):
  launcher: bin/crova-video-cuda    the NVIDIA launcher (default bin/crova-video); --gpu then indexes the GPUs it sees
  prompt_ids: [p000, ...]           a subset of the prompt set, in the prompt set's order
  prediction_seeds: [1001]          seeds whose runs also keep the predicted clean latent at every step (--save-predictions)
  conditions.X.prompt_ids           this condition runs only these prompts (e.g. a repeat of two runs in a second process)
  conditions.X.prefix_args          arguments placed right after the target, before the run's own (a wrapper such as
                                    crova.video.checks.cudnn_mode --mode benchmark crova.video.generate.wan_diffusers)
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]  # src/crova/video/ -> repository root
LAUNCHERS = ("bin/crova-video", "bin/crova-video-cuda")


@dataclass
class Run:
    condition: str
    prompt_id: str
    prompt: str
    seed: int
    out: Path  # relative to REPO
    noise: Path
    cmd: list[str]  # IMAGE TARGET ARGS..., without bin/crova-video options

    @property
    def name(self) -> str:
        return f"{self.condition}/{self.prompt_id}_s{self.seed}"

    def state(self) -> str:
        d = REPO / self.out
        if not d.exists():
            return "todo"
        if not (d / "manifest.json").exists():
            return "failed"
        return "done"


def load(config: Path):
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    prompts = yaml.safe_load((REPO / cfg["prompts"]).read_text(encoding="utf-8"))["prompts"]
    if cfg.get("launcher", "bin/crova-video") not in LAUNCHERS:
        sys.exit(f"error: launcher must be one of {LAUNCHERS}, got {cfg['launcher']!r}")
    launcher = REPO / cfg.get("launcher", "bin/crova-video")
    if not (launcher.is_file() and os.access(launcher, os.X_OK)):
        sys.exit(f"error: launcher {launcher} is missing or not executable")
    def subset(ids, where):
        unknown = set(ids) - {p["id"] for p in prompts}
        if unknown:
            sys.exit(f"error: {where} prompt_ids not in the selected prompts: {', '.join(sorted(unknown))}")
        return [p for p in prompts if p["id"] in ids]

    if "prompt_ids" in cfg:
        prompts = subset(cfg["prompt_ids"], "campaign")
    runs = []
    for cond, c in cfg["conditions"].items():
        for p in (subset(c["prompt_ids"], cond) if "prompt_ids" in c else prompts):
            for seed in cfg["seeds"]:
                out = Path("runs") / cfg["campaign"] / cond / f"{p['id']}_s{seed}"
                noise = Path(cfg["noise"].format(seed=seed))
                args = ["--model", cfg["model"], "--noise", str(noise), "--prompt", p["text"],
                        "--negative-prompt", cfg["negative_prompt"],
                        "--height", str(cfg["height"]), "--width", str(cfg["width"]),
                        "--frames", str(cfg["frames"]), "--steps", str(cfg["steps"]),
                        "--guidance", str(cfg["guidance"]), "--fps", str(cfg["fps"])]
                if seed in cfg["full_seeds"]:
                    args.append("--save-full")
                if seed in cfg.get("prediction_seeds", []):
                    args.append("--save-predictions")
                args += list(c["args"]) + ["--out", str(out)]
                cmd = [c["image"], c["target"], *c.get("prefix_args", []), *args]
                runs.append(Run(cond, p["id"], p["text"], seed, out, noise, cmd))
    return cfg, runs


def snapshot(config: Path, cfg) -> str:
    return (f"# Config as launched: {config.relative_to(REPO)}\n" + config.read_text(encoding="utf-8")
            + f"\n# Prompt set as launched: {cfg['prompts']}\n"
            + "".join(f"# {line}\n" for line in (REPO / cfg["prompts"]).read_text(encoding="utf-8").splitlines()))


def freeze(config: Path, cfg):
    path = REPO / "runs" / cfg["campaign"] / "campaign.yaml"
    text = snapshot(config, cfg)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            sys.exit(f"error: {path} differs from the current config or prompt set; "
                     "a changed campaign needs a new campaign name")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written whole, then linked into place: drivers started together (--shard) never read a partial file.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.link(tmp, path)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != text:
            sys.exit(f"error: {path} differs from the current config or prompt set")
    finally:
        tmp.unlink()


def parse_gpus(spec: str) -> list[int]:
    gpus = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        gpus += list(range(int(a), int(b or a) + 1))
    return gpus


def log_name(cfg, run: Run) -> str:
    base = f"{cfg['campaign']}_{run.condition}_{run.prompt_id}_s{run.seed}"
    # gpu-run names logs NAME_<UTC time>.log (gpu-pool v1.7.0 and later); older runs wrote NAME.log
    old = run_logs(cfg, run)
    if old:
        raise RuntimeError(f"logs/{old[-1].name} exists but the run is not done; inspect it and the "
                           f"run directory, then move both aside (or rerun with --move-failed)")
    return base


def launch(cfg, gpu: int, log: str, cmd: list[str]) -> int:
    launcher = REPO / cfg.get("launcher", "bin/crova-video")
    return subprocess.run([str(launcher), "--gpu", str(gpu), "--log", log, *cmd], cwd=REPO,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


def cmd_plan(cfg, runs):
    counts = {}
    for r in runs:
        s = r.state()
        counts[s] = counts.get(s, 0) + 1
        if s != "todo":
            print(f"{s:10s} {r.name}")
    missing = sorted({str(r.noise) for r in runs if not (REPO / r.noise).exists()})
    print(f"{len(runs)} runs: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print("missing noise: " + (", ".join(missing) if missing else "none"))


def cmd_noise(cfg, runs, gpu: int):
    for seed in cfg["seeds"]:
        noise = Path(cfg["noise"].format(seed=seed))
        if (REPO / noise).exists():
            continue
        log = f"noise_{noise.stem}"
        rc = launch(cfg, gpu, log, ["diffusers", "crova.video.generate.noise", "--seed", str(seed),
                             "--frames", str(cfg["frames"]), "--height", str(cfg["height"]),
                             "--width", str(cfg["width"]), "--out", str(noise)])
        print(f"{'ok' if rc == 0 else 'FAILED'} {noise} (logs/{log}_<time>.log)")
        if rc:
            sys.exit(1)


def run_logs(cfg, run: Run) -> list[Path]:
    base = f"{cfg['campaign']}_{run.condition}_{run.prompt_id}_s{run.seed}"
    return sorted((REPO / "logs").glob(f"{base}.log")) + sorted((REPO / "logs").glob(f"{base}_[0-9]*T[0-9]*Z.log"))


def move_failed(cfg, runs: list[Run]) -> int:
    """Move the directories and logs of unfinished runs aside (never delete); return how many runs were moved."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    moved = 0
    for r in runs:
        if r.state() == "done":
            continue
        logs = run_logs(cfg, r)
        if r.state() == "todo" and not logs:
            continue
        if r.state() == "failed":
            dest = REPO / "runs" / cfg["campaign"] / "_interrupted" / stamp / r.condition / r.out.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            (REPO / r.out).rename(dest)
            print(f"moved {r.out} -> {dest.relative_to(REPO)}", flush=True)
        for log in logs:
            dest = REPO / "logs" / "_interrupted" / stamp / log.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            log.rename(dest)
            print(f"moved logs/{log.name} -> {dest.relative_to(REPO)}", flush=True)
        moved += 1
    return moved


def cmd_run(config: Path, cfg, runs, gpus: list[int], only: list[str] | None, shard: tuple[int, int] | None,
            move: bool = False):
    if shard:
        k, n = shard
        runs = [r for i, r in enumerate(runs) if i % n == k]
    if only:
        unknown = set(only) - {r.name for r in runs}
        if unknown:
            sys.exit(f"error: unknown runs: {', '.join(sorted(unknown))}")
        runs = [r for r in runs if r.name in only]
    if move:
        print(f"{move_failed(cfg, runs)} unfinished runs moved aside", flush=True)
    failed = [r.name for r in runs if r.state() == "failed"]
    if failed:
        sys.exit("error: failed runs (directory without manifest), move them aside first:\n  " + "\n  ".join(failed))
    missing = sorted({str(r.noise) for r in runs if not (REPO / r.noise).exists()})
    if missing:
        sys.exit(f"error: missing noise {', '.join(missing)}; run the 'noise' command first")
    todo = [r for r in runs if r.state() == "todo"]
    print(f"{len(todo)} runs to do on GPUs {gpus}")
    if not todo:
        return
    freeze(config, cfg)

    work: queue.Queue[Run] = queue.Queue()
    for r in todo:
        work.put(r)
    lock = threading.Lock()
    failures = []

    def worker(gpu: int):
        while True:
            try:
                r = work.get_nowait()
            except queue.Empty:
                return
            note = ""
            try:
                rc = launch(cfg, gpu, log_name(cfg, r), r.cmd)
            except (RuntimeError, OSError) as e:
                rc, note = 1, f": {e}"
            with lock:
                print(f"{'ok' if rc == 0 else 'FAILED'} gpu{gpu} {r.name}{note}", flush=True)
                if rc:
                    failures.append(r.name)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failures:
        sys.exit(f"{len(failures)} runs failed:\n  " + "\n  ".join(failures))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="crova video-campaign")
    ap.add_argument("command", choices=["plan", "noise", "run"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--gpu", type=int, help="noise: GPU for bin/crova-video")
    ap.add_argument("--gpus", help="run: e.g. 0-7 or 0,2,5")
    ap.add_argument("--only", nargs="+", help="run: COND/PID_sSEED names from 'plan'")
    ap.add_argument("--shard", help="run: K/N, this driver's share of the runs (0 <= K < N)")
    ap.add_argument("--move-failed", action="store_true",
                    help="run: first move unfinished runs' directories and logs aside (resuming after preemption)")
    args = ap.parse_args(argv)
    shard = None
    if args.shard:
        k, _, n = args.shard.partition("/")
        if not (k.isdigit() and n.isdigit() and 0 <= int(k) < int(n)):
            ap.error("--shard must be K/N with 0 <= K < N")
        shard = (int(k), int(n))
    config = args.config.resolve()
    cfg, runs = load(config)
    if args.command == "plan":
        cmd_plan(cfg, runs)
    elif args.command == "noise":
        if args.gpu is None:
            ap.error("noise needs --gpu")
        cmd_noise(cfg, runs, args.gpu)
    else:
        if not args.gpus:
            ap.error("run needs --gpus")
        cmd_run(config, cfg, runs, parse_gpus(args.gpus), args.only, shard, args.move_failed)


if __name__ == "__main__":
    main()
