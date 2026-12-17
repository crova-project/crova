"""Score videos with VideoAlign/VideoReward inside scorer.sif (the fixed scorer, ADR 0010).

Uses VideoAlign's own VideoVLMRewardInference with two explicit changes and no
source patches: attention is SDPA (VideoAlign's disable_flash_attn2 switch;
FlashAttention-2 is CUDA-only here), and the base model is the pinned local
Qwen2-VL-2B-Instruct snapshot instead of the moving "main" revision. Each video
is scored on its own (batch size 1) so padding cannot couple videos.
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import inference  # /opt/VideoAlign in scorer.sif
import torch

from crova.video.provenance import code_provenance


def hf_snapshot(repo_id: str, revision: str) -> str:
    """A pinned snapshot folder in the Hugging Face cache ($HF_HOME, default ~/.cache/huggingface)."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return str(home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision)


# The pinned scorer (reward model and its base model) at fixed revisions.
REWARD_DIR = hf_snapshot("KlingTeam/VideoReward", "4f26600130683e6f1de9f5d463887f28e8ef995c")
BASE_MODEL = hf_snapshot("Qwen/Qwen2-VL-2B-Instruct", "895c3a49bc3fa70a340399125c650a463535e71c")


def build_scorer(reward_dir: str, base_model: str):
    original_training_config = inference.TrainingConfig
    original_load_configs = inference.load_configs_from_json

    def training_config_sdpa(**kwargs):
        kwargs["disable_flash_attn2"] = True
        return original_training_config(**kwargs)

    def load_configs_pinned(config_path):
        data_config, x, model_config, peft_config, inference_config = original_load_configs(config_path)
        model_config["model_name_or_path"] = base_model
        return data_config, x, model_config, peft_config, inference_config

    inference.TrainingConfig = training_config_sdpa
    inference.load_configs_from_json = load_configs_pinned
    return inference.VideoVLMRewardInference(reward_dir, device="cuda", dtype=torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, nargs="+", required=True)
    ap.add_argument("--prompt", required=True, help="text prompt the videos were generated from")
    ap.add_argument("--repeats", type=int, default=1, help="score each video this many times (determinism check)")
    ap.add_argument("--reward-dir", default=REWARD_DIR)
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    scorer = build_scorer(args.reward_dir, args.base_model)
    norm = scorer.inference_config
    results = []
    with torch.no_grad():
        for video in args.videos:
            raw_runs = []
            for _ in range(args.repeats):
                raw = scorer.reward([str(video.resolve())], [args.prompt], use_norm=False)[0]
                raw_runs.append({k: raw[k] for k in ("VQ", "MQ", "TA")})
            first = raw_runs[0]
            normed = {k: (first[k] - norm[f"{k}_mean"]) / norm[f"{k}_std"] for k in ("VQ", "MQ", "TA")}
            normed["Overall"] = sum(normed.values())
            results.append({
                "video": str(video),
                "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                "raw": raw_runs,
                "repeats_identical": all(r == first for r in raw_runs),
                "normalized": normed,
            })
            print(video, "raw", first, "normalized", {k: round(v, 4) for k, v in normed.items()},
                  "repeats_identical", results[-1]["repeats_identical"])

    manifest = {
        "script": "crova.video.score.videoreward",
        **code_provenance(),
        "scorer": "VideoAlign/VideoReward",
        "videoalign_commit": Path("/opt/VideoAlign/.upstream_commit").read_text().strip(),
        "reward_dir": args.reward_dir, "base_model": args.base_model,
        "attention": "sdpa", "dtype": "bfloat16", "batch_size": 1,
        "data_config": {k: getattr(scorer.data_config, k) for k in ("fps", "num_frames", "max_frame_pixels", "sample_type", "prompt_template_type")},
        "prompt": args.prompt,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "hip": torch.version.hip, "python": platform.python_version(),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
