"""Record FastVideo's predicted clean latent (x0) inside its worker process (ADR 0024).

FastVideo runs the pipeline in a spawned worker, so a patch in the generation script's process does not reach it.
VideoGenerator.executor.collective_rpc(fn) runs fn(worker) in the worker (fastvideo.utils.run_method): install_x0
wraps FlowUniPCMultistepScheduler.convert_model_output there (called once per step, from step()), and collect_x0
returns and clears what it recorded. The wrapper returns the same tensor, so sampling is unchanged.
"""
_STATE = {"x0": [], "sigmas": [], "installed": False}


def install_x0(worker) -> dict:
    from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import FlowUniPCMultistepScheduler

    if _STATE["installed"]:
        raise RuntimeError("x0 recorder already installed in this worker")
    orig = FlowUniPCMultistepScheduler.convert_model_output

    def record(self, model_output, *args, sample=None, **kwargs):
        x0 = orig(self, model_output, *args, sample=sample, **kwargs)
        _STATE["x0"].append(x0.detach().cpu().clone())
        _STATE["sigmas"].append(float(self.sigmas[self.step_index]))
        return x0

    FlowUniPCMultistepScheduler.convert_model_output = record
    _STATE["installed"] = True
    return {"installed": True}


def collect_x0(worker) -> dict:
    out = {"x0": list(_STATE["x0"]), "sigmas": list(_STATE["sigmas"])}
    _STATE["x0"].clear()
    _STATE["sigmas"].clear()
    return out


def collect_memory(worker) -> dict:
    """The worker's GPU and its peak memory since start: allocated by tensors, and reserved by PyTorch's cache."""
    import torch

    return {"device": torch.cuda.get_device_name(),
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_mem_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}


def cap_memory(worker, gib: float) -> dict:
    """Limit this worker's PyTorch memory to gib GiB: at the limit PyTorch frees its cache and retries, then fails."""
    import torch

    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    if gib * 2**30 > total:
        raise ValueError(f"worker memory cap {gib} GiB is more than the GPU's {total / 2**30:.2f} GiB")
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(gib * 2**30 / total)
    return {"fraction": gib * 2**30 / total}
