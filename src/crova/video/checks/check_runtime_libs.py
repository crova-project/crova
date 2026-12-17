"""Print the GPU name and any loaded library that comes from the host ROCm (/opt/rocm)."""
import torch

torch.zeros(1).cuda()
print("device_name", repr(torch.cuda.get_device_name(0)))
maps = {l.split()[-1] for l in open("/proc/self/maps") if "/" in l.split()[-1]}
print("from_/opt/rocm", sorted(p for p in maps if p.startswith("/opt/rocm")))
print("hip_runtime", sorted(p for p in maps if "amdhip64" in p))
