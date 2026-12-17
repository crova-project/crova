"""Run a repository script under a chosen MIOpen find mode (diagnostic only; experiments/E03).

bin/crova-video fixes rule-based selection (ADR 0022: fresh user find database, MIOPEN_FIND_MODE=FAST). This wrapper
overrides the mode inside the process before torch loads, keeping wmvm's fresh, empty database, so a run can
be repeated under timing-based selection: DEFAULT unsets the variable (MIOpen's default, as in the v1 runs, whose
manifests record no mode), NORMAL benchmarks every solver for every new shape. The target
script records the mode it ran under in its manifest (crova.video.provenance.kernel_selection). Never use it for
campaign runs.

  bin/crova-video --gpu 7 --log X diffusers crova.video.checks.miopen_mode --mode NORMAL [--log-solvers] \
      -- crova.video.generate.wan_diffusers ARGS...

--hash-patch-embed FILE records the SHA-256 of the first outputs of Wan's patch embedding (the Conv3d with 48 in
and 3072 out channels: the first four calls, i.e. steps 0 and 1, conditional then unconditional) to FILE, without changing the computation.
--hash-conv C_IN,C_OUT hashes a different Conv3d instead (e.g. 3,1280: Qwen2-VL's patch embedding in the scorer,
experiments/E09 part 2); --patch-embed-fp32 always targets Wan's 48->3072 layer.
--env MIOPEN_X=V sets further MIOpen variables before torch loads, e.g. a solver switch (experiments/E07).
--no-miopen turns MIOpen off for the target (torch.backends.cudnn.enabled = False): convolutions then run
PyTorch's own implementation, i.e. a different kernel for every convolution (experiments/E09 part 2).
--hash-steps FILE writes the SHA-256 of every step latent (as crova.video.outputs hashes them) to FILE after each step,
so a run that dies in the decoder still leaves its trajectory (diffusers WanPipeline only; experiments/E06, E07).
--patch-embed-fp32 computes that patch embedding in FP32 (BF16 input, weight and bias upcast; output cast back to
the input dtype); every other operation is unchanged (experiments/E10).
--transformer-fp32 FILE casts the whole Wan transformer to FP32 when WanPipeline is called (the pipeline then feeds it
FP32 latents and text embeddings), and moves it to the CPU after the last step so the FP32 decode fits; text encoder
and VAE unchanged. The run's manifest still says
transformer_dtype "bfloat16" (hard-coded in run_wan_diffusers.py); FILE records the dtype actually used
(diffusers only; experiments/E14).
"""
import argparse
import atexit
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["DEFAULT", "NORMAL", "FAST"], required=True)
ap.add_argument("--hash-patch-embed", metavar="FILE")
ap.add_argument("--env", action="append", default=[], metavar="MIOPEN_X=V")
ap.add_argument("--patch-embed-fp32", action="store_true")
ap.add_argument("--hash-steps", metavar="FILE")
ap.add_argument("--hash-conv", default="48,3072", metavar="C_IN,C_OUT")
ap.add_argument("--no-miopen", action="store_true")
ap.add_argument("--transformer-fp32", metavar="FILE")
ap.add_argument("--log-solvers", action="store_true", help="MIOPEN_LOG_LEVEL=6: log each convolution's solver")
ap.add_argument("script")
ap.add_argument("args", nargs=argparse.REMAINDER)
a = ap.parse_args()
if "torch" in sys.modules:
    raise RuntimeError("torch already imported; the find mode would not apply")
if not os.environ.get("MIOPEN_USER_DB_PATH"):
    raise RuntimeError("MIOPEN_USER_DB_PATH not set; launch through bin/crova-video")
if a.mode == "DEFAULT":
    os.environ.pop("MIOPEN_FIND_MODE", None)
else:
    os.environ["MIOPEN_FIND_MODE"] = a.mode
if a.log_solvers:
    os.environ["MIOPEN_LOG_LEVEL"] = "6"
for kv in a.env:
    k, sep, v = kv.partition("=")
    if not (sep and k.startswith("MIOPEN_")):
        raise ValueError(f"--env takes MIOPEN_*=VALUE, got {kv!r}")
    os.environ[k] = v
    print(f"miopen_mode: {k}={v}", flush=True)
args = a.args[1:] if a.args[:1] == ["--"] else a.args
if a.hash_patch_embed or a.patch_embed_fp32:
    import hashlib

    import torch
    hashes, n_fp32 = [], [0]
    original = torch.nn.Conv3d.forward

    def is_patch_embed(m):
        return m.in_channels == 48 and m.out_channels == 3072

    hash_in, hash_out = (int(c) for c in a.hash_conv.split(","))

    def forward(self, x):
        if a.patch_embed_fp32 and is_patch_embed(self):
            n_fp32[0] += 1
            b = None if self.bias is None else self.bias.float()
            y = self._conv_forward(x.float(), self.weight.float(), b).to(x.dtype)
        else:
            y = original(self, x)
        if a.hash_patch_embed and (self.in_channels, self.out_channels) == (hash_in, hash_out) and len(hashes) < 4:
            hashes.append({"dtype": str(y.dtype), "shape": list(y.shape),
                           "sha256": hashlib.sha256(y.detach().contiguous().view(torch.int16).cpu().numpy()
                                                    .tobytes()).hexdigest()})
        return y

    torch.nn.Conv3d.forward = forward
    if a.patch_embed_fp32:
        atexit.register(lambda: print(f"miopen_mode: patch embedding computed in FP32 {n_fp32[0]} times", flush=True))
    if a.hash_patch_embed:
        atexit.register(lambda: open(a.hash_patch_embed, "w").write(json.dumps(
            {"mode": a.mode, "env": a.env, "patch_embed_fp32": a.patch_embed_fp32, "hash_conv": a.hash_conv,
             "no_miopen": a.no_miopen,
             "patch_embed_outputs": hashes}, indent=2)))
if a.hash_steps:
    import diffusers

    from crova.video.provenance import sha256_tensor
    step_hashes = []
    original_call = diffusers.WanPipeline.__call__

    def call(self, *c_args, callback_on_step_end=None, **c_kwargs):
        def hashing(pipeline, i, t, kw):
            step_hashes.append(sha256_tensor(kw["latents"].detach().cpu().clone()))
            open(a.hash_steps, "w").write(json.dumps({"mode": a.mode, "env": a.env, "patch_embed_fp32":
                                                      a.patch_embed_fp32, "step_latent_sha256": step_hashes}, indent=2))
            return callback_on_step_end(pipeline, i, t, kw) if callback_on_step_end else kw
        c_kwargs.setdefault("callback_on_step_end_tensor_inputs", ["latents"])
        return original_call(self, *c_args, callback_on_step_end=hashing, **c_kwargs)

    diffusers.WanPipeline.__call__ = call
if a.transformer_fp32:
    import diffusers
    import torch
    inner_call = diffusers.WanPipeline.__call__

    def call_fp32(self, *c_args, **c_kwargs):
        self.transformer.to(torch.float32)
        dtypes = sorted({str(q.dtype) for q in self.transformer.parameters()})
        open(a.transformer_fp32, "w").write(json.dumps(
            {"transformer_param_dtypes": dtypes, "mode": a.mode, "env": a.env, "script": a.script, "args": args,
             "git_commit": os.environ.get("CROVA_GIT_COMMIT"), "git_dirty": os.environ.get("CROVA_GIT_DIRTY"),
             "note": "supersedes the run manifest's transformer_dtype"}, indent=2))
        print(f"miopen_mode: transformer parameters cast to {dtypes}", flush=True)
        user_cb = c_kwargs.pop("callback_on_step_end", None)

        def offload_after_last(pipeline, i, t, kw):
            out = user_cb(pipeline, i, t, kw) if user_cb else kw
            if i == len(pipeline.scheduler.timesteps) - 1:  # FP32 weights would not leave room for the FP32 decode
                pipeline.transformer.to("cpu")
                torch.cuda.empty_cache()
                print("miopen_mode: transformer moved to CPU after the last step", flush=True)
            return out
        return inner_call(self, *c_args, callback_on_step_end=offload_after_last, **c_kwargs)

    diffusers.WanPipeline.__call__ = call_fp32
if a.no_miopen:
    import torch
    torch.backends.cudnn.enabled = False
    atexit.register(lambda: print(f"miopen_mode: cudnn.enabled={torch.backends.cudnn.enabled} at exit", flush=True))
from crova.video.target import run_target  # noqa: E402

run_target(a.script, args)
