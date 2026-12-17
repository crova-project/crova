"""VideoReward with the whole reward model in FP32 (experiments/E17); otherwise as crova.video.score.videoreward.

  bin/crova-video --gpu N --log X scorer experiments/video_fp32/score_fp32.py --videos A.mp4 ... --prompt P --out X.json [--repeats 2]

Same VideoAlign inference path, SDPA attention and pinned base model as score_videos.py (imported from there); the
model config's torch_dtype ("bfloat16") is replaced by "float32" and the inferencer is built with dtype float32, so the
model loads and runs in FP32. The output has score_videos.py's format plus the parameter dtypes actually loaded.
"""
import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import inference  # /opt/VideoAlign in scorer.sif
import torch

from crova.video.provenance import code_provenance
from crova.video.score import videoreward as score_videos  # noqa: E402


def build_scorer_fp32(reward_dir: str, base_model: str):
    original_training_config = inference.TrainingConfig
    original_load_configs = inference.load_configs_from_json

    def training_config_sdpa(**kwargs):
        kwargs["disable_flash_attn2"] = True
        return original_training_config(**kwargs)

    def load_configs_fp32(config_path):
        data_config, x, model_config, peft_config, inference_config = original_load_configs(config_path)
        model_config["model_name_or_path"] = base_model
        model_config["torch_dtype"] = "float32"
        return data_config, x, model_config, peft_config, inference_config

    inference.TrainingConfig = training_config_sdpa
    inference.load_configs_from_json = load_configs_fp32
    return inference.VideoVLMRewardInference(reward_dir, device="cuda", dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, nargs="+", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    scorer = build_scorer_fp32(score_videos.REWARD_DIR, score_videos.BASE_MODEL)
    dtypes = Counter(str(p.dtype) for p in scorer.model.parameters())
    if set(dtypes) != {"torch.float32"}:
        raise SystemExit(f"model not all FP32: {dict(dtypes)}")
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
            results.append({"video": str(video), "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                            "raw": raw_runs, "repeats_identical": all(r == first for r in raw_runs), "normalized": normed})
            print(video, {k: round(v, 4) for k, v in normed.items()}, "repeats_identical", results[-1]["repeats_identical"])
    manifest = {"script": "experiments/video_fp32/score_fp32.py", **code_provenance(), "scorer": "VideoAlign/VideoReward",
                "videoalign_commit": Path("/opt/VideoAlign/.upstream_commit").read_text().strip(),
                "reward_dir": score_videos.REWARD_DIR, "base_model": score_videos.BASE_MODEL, "attention": "sdpa",
                "dtype": "float32", "param_dtypes": dict(dtypes), "batch_size": 1,
                "data_config": {k: getattr(scorer.data_config, k) for k in ("fps", "num_frames", "max_frame_pixels", "sample_type", "prompt_template_type")},
                "prompt": args.prompt, "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                "hip": torch.version.hip, "python": platform.python_version(), "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
