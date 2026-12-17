"""Hashes and code provenance recorded in every run manifest."""
import hashlib
import os

import torch


def sha256_tensor(t: torch.Tensor) -> str:
    """SHA-256 of a tensor's raw bytes (dtype and layout sensitive)."""
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def code_provenance() -> dict:
    """Git state of this repository, as exported by bin/crova-video (containers have no git).

    Fails loudly when run outside the launcher, so no manifest is written without it.
    """
    commit = os.environ.get("CROVA_GIT_COMMIT")
    dirty = os.environ.get("CROVA_GIT_DIRTY")
    if not commit or dirty not in ("0", "1"):
        raise RuntimeError("CROVA_GIT_COMMIT/CROVA_GIT_DIRTY not set; launch through bin/crova-video")
    return {"git_commit": commit, "git_dirty": dirty == "1"}


def kernel_selection() -> dict:
    """How the convolution library picks algorithms in this run (ADR 0022)."""
    return {
        "miopen_find_mode": os.environ.get("MIOPEN_FIND_MODE"),
        "miopen_user_db_path": os.environ.get("MIOPEN_USER_DB_PATH"),
        "cudnn_version": torch.backends.cudnn.version() if torch.version.cuda else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        # TF32 (NVIDIA Ampere and newer): FP32 convolutions and matmuls may run with a 10-bit mantissa (E27).
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    }
