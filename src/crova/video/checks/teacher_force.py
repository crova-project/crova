"""Run run_wan_diffusers.py teacher-forced on a reference trajectory and record the velocity at every step.

One-step error (CONTEXT.md): at every denoising step the transformer receives the reference run's input latent (the
noise at step 0, the reference's step latent i-1 at step i), so each step's prediction is a one-step measurement on an
identical input (ADR 0016). After each step the pipeline's latents are replaced by the reference's step latent i
(diffusers' callback_on_step_end, composed with the script's own callback, which still records the latent the
scheduler produced); the last step is not replaced, so the decoded frames are the arm's own. The prompt embeddings
the transformer receives are hashed at step 0 (an identical input includes them). The scheduler's model output (the guided velocity v) and its input sample are recorded at every
step through UniPCMultistepScheduler.step; v at the steps named by --save-steps is written to --out-dir as
v_step_XXX.pt, and every step's v and input hashes go to --out-dir/teacher_force.json. A run forced onto its own
trajectory computes exactly what a free run computes (E23 checks this). Diagnostic only; never for campaign runs.

  bin/crova-video --gpu 7 --log X diffusers [crova.video.checks.miopen_mode --mode DEFAULT --] crova.video.checks.teacher_force \
      --ref-steps runs/.../step_latents --out-dir DIR [--save-steps 0,10,20] -- crova.video.generate.wan_diffusers ARGS...
(miopen_mode.py runs this script as its target; this script then runs the generation script.)
"""
import argparse
import atexit
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ref-steps", type=Path, required=True, help="the reference run's step_latents directory")
ap.add_argument("--out-dir", type=Path, required=True)
ap.add_argument("--save-steps", default="", help="comma-separated steps whose velocity is saved (hashes always)")
ap.add_argument("script")
ap.add_argument("args", nargs=argparse.REMAINDER)
a = ap.parse_args()
save_steps = {int(s) for s in a.save_steps.split(",") if s}
if not (a.ref_steps / "step_000.pt").exists():
    raise FileNotFoundError(f"{a.ref_steps}/step_000.pt not found")
a.out_dir.mkdir(parents=True, exist_ok=False)

import diffusers  # noqa: E402
import torch  # noqa: E402
from diffusers import UniPCMultistepScheduler, WanPipeline  # noqa: E402

from crova.video.provenance import sha256_tensor  # noqa: E402

record = {"ref_steps": str(a.ref_steps), "v_sha256": [], "input_sha256": [], "v_dtype": None, "replaced": 0,
          "prompt_embeds_sha256": None, "negative_prompt_embeds_sha256": None}

orig_step = UniPCMultistepScheduler.step


def step(self, model_output, timestep, sample, *s_args, **s_kwargs):
    i = len(record["v_sha256"])
    v = model_output.detach().cpu().clone()
    record["v_sha256"].append(sha256_tensor(v))
    record["input_sha256"].append(sha256_tensor(sample))
    record["v_dtype"] = str(v.dtype)
    if i in save_steps:
        torch.save(v, a.out_dir / f"v_step_{i:03d}.pt")
    return orig_step(self, model_output, timestep, sample, *s_args, **s_kwargs)


UniPCMultistepScheduler.step = step

orig_call = WanPipeline.__call__


def call(self, *c_args, callback_on_step_end=None, callback_on_step_end_tensor_inputs=("latents",), **c_kwargs):
    def force(pipeline, i, t, kw):
        if callback_on_step_end is not None:
            kw = callback_on_step_end(pipeline, i, t, kw)
        if i == 0:
            record["prompt_embeds_sha256"] = sha256_tensor(kw["prompt_embeds"])
            record["negative_prompt_embeds_sha256"] = sha256_tensor(kw["negative_prompt_embeds"])
        if i == pipeline.num_timesteps - 1:
            return kw  # last step: keep the arm's own final latent (its frames are decoded from it)
        ref = torch.load(a.ref_steps / f"step_{i:03d}.pt")
        lat = kw["latents"]
        if ref.shape != lat.shape or ref.dtype != lat.dtype:
            raise ValueError(f"reference step {i}: {tuple(ref.shape)} {ref.dtype} vs {tuple(lat.shape)} {lat.dtype}")
        kw["latents"] = ref.to(lat.device)
        record["replaced"] += 1
        return kw
    inputs = list(dict.fromkeys([*callback_on_step_end_tensor_inputs, "latents", "prompt_embeds",
                                 "negative_prompt_embeds"]))
    return orig_call(self, *c_args, callback_on_step_end=force, callback_on_step_end_tensor_inputs=inputs, **c_kwargs)


WanPipeline.__call__ = call


def write():
    record["saved_steps"] = sorted(save_steps)
    record["diffusers"] = diffusers.__version__
    (a.out_dir / "teacher_force.json").write_text(json.dumps(record, indent=1))


atexit.register(write)
args = a.args[1:] if a.args[:1] == ["--"] else a.args
from crova.video.target import run_target  # noqa: E402

run_target(a.script, args)
