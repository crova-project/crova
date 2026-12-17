"""E19 control: FP32 raw outputs of v1's 4 seed videos equal E17's FP32 raw outputs of the same files. Host, stdlib.

  python3 experiments/video_fp32/e19_control.py

Joins by video_sha256 and requires the same prompt string; prints the count of prompts whose 4 videos all match exactly, and exits 1 if any differs.
"""
import json
import sys
from pathlib import Path

bad = []
for i in range(48):
    p = f"p{i:03d}"
    ma = json.loads(Path(f"runs/e19-fp32-selection/v1/{p}.json").read_text())
    mb = json.loads(Path(f"runs/e17-fp32-scorer/scores/{p}.json").read_text())
    a = {r["video_sha256"]: r["raw"][0] for r in ma["results"]}
    b = {r["video_sha256"]: r["raw"][0] for r in mb["results"]}
    if len(a) != 4 or ma["prompt"] != mb["prompt"] or any(b.get(h) != v for h, v in a.items()):
        bad.append(p)
print(f"control: {48 - len(bad)}/48 prompts equal", "differ: " + " ".join(bad) if bad else "")
sys.exit(1 if bad else 0)
