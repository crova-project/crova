"""Check that mp4 files read back with the expected frame count and fps through decord (experiments/E15 smoke).

  bin/crova-video --gpu N --log X scorer crova.video.checks.check_mp4 --frames 121 --fps 24 A.mp4 B.mp4 ...

Fails on the first file that does not match.
"""
import argparse

import decord


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("videos", nargs="+")
    a = ap.parse_args()
    for v in a.videos:
        r = decord.VideoReader(v)
        n, fps = len(r), r.get_avg_fps()
        if n != a.frames or abs(fps - a.fps) > 1e-3:
            raise SystemExit(f"{v}: {n} frames at {fps} fps, expected {a.frames} at {a.fps}")
        print("ok", v, n, fps, r[0].shape)


if __name__ == "__main__":
    main()
