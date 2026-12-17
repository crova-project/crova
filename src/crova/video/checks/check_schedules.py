import torch
from diffusers import UniPCMultistepScheduler
from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import FlowUniPCMultistepScheduler

d=UniPCMultistepScheduler.from_pretrained("Wan-AI/Wan2.2-TI2V-5B-Diffusers", subfolder="scheduler"); d.set_timesteps(30)
f=FlowUniPCMultistepScheduler(shift=5.0); f.set_timesteps(30)
print("diffusers sigmas", d.sigmas.dtype, [round(x,6) for x in d.sigmas[:3].tolist()], [round(x,6) for x in d.sigmas[-4:].tolist()])
print("fastvideo sigmas", f.sigmas.dtype, [round(x,6) for x in f.sigmas[:3].tolist()], [round(x,6) for x in f.sigmas[-4:].tolist()])
print("max |sigma diff| default:", (d.sigmas.double()-f.sigmas.double()).abs().max().item())
shift=5.0
target=d.sigmas[:-1].double().numpy()
inv=target/(shift-(shift-1)*target)
g=FlowUniPCMultistepScheduler(shift=5.0); g.set_timesteps(sigmas=inv)
print("controlled sigmas exact", torch.equal(g.sigmas.float(), d.sigmas.float()), "max diff", (g.sigmas.double()-d.sigmas.double()).abs().max().item())
print("controlled timesteps exact", torch.equal(g.timesteps.cpu(), d.timesteps.cpu().to(torch.int64)))
