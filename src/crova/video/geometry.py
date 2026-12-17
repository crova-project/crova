"""Latent geometry of Wan 2.2 TI2V-5B, shared by the noise and run scripts.

The VAE compresses 4 frames into one latent frame (plus the first frame on its
own) and 16x16 pixels into one latent position; the DiT patchifies latents 2x2,
so pixel height and width must be multiples of 32.
"""
LATENT_CHANNELS = 48
TEMPORAL_STRIDE = 4
SPATIAL_STRIDE = 16
PATCH = 2


def check_video_size(frames: int, height: int, width: int) -> None:
    if frames < 1 or (frames - 1) % TEMPORAL_STRIDE != 0:
        lower = (frames - 1) // TEMPORAL_STRIDE * TEMPORAL_STRIDE + 1
        raise ValueError(f"--frames must be 4k+1 (e.g. 49, 81, 121); got {frames}, "
                         f"nearest valid: {max(lower, 1)} or {lower + TEMPORAL_STRIDE}")
    for name, v in (("height", height), ("width", width)):
        if v % (SPATIAL_STRIDE * PATCH) != 0:
            raise ValueError(f"--{name} must be a multiple of {SPATIAL_STRIDE * PATCH}; got {v}")


def latent_shape(frames: int, height: int, width: int) -> tuple[int, int, int, int, int]:
    check_video_size(frames, height, width)
    return (1, LATENT_CHANNELS, (frames - 1) // TEMPORAL_STRIDE + 1,
            height // SPATIAL_STRIDE, width // SPATIAL_STRIDE)
