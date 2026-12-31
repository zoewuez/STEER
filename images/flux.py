"""STEER / TSR / SMC inside the stock FLUX.1-dev and SD3 pipelines."""
import numpy as np
import torch
from diffusers import FluxPipeline, StableDiffusion3Pipeline

import hparams as hp
from steer import default_lam_end
from steer.flow import FlowSMC, FlowSteer, SteerSDEScheduler, initial_noise


class Flux:
    """FLUX.1-dev: guidance-distilled (one transformer call per score), packed latents."""

    def __init__(self, path=hp.FLUX_PATH, device='cuda'):
        self.device = device
        self.pipe = FluxPipeline.from_pretrained(path, torch_dtype=torch.bfloat16).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        h = 2 * (hp.SIZE // (self.pipe.vae_scale_factor * 2))
        self.shape = (h * h // 4, self.pipe.transformer.config.in_channels)
        self.d = int(np.prod(self.shape))
        self.nfe = 0

    @torch.no_grad()
    def sample(self, prompt, method, lam, m=hp.M, steps=hp.STEPS, seed=0):
        """One image at m * steps NFE, whatever the method. Returns the latent of the coldest replica."""
        M, n_steps = (1, m * steps) if method == 'tsr' else (m, steps)
        sched = SteerSDEScheduler.from_config(self.pipe.scheduler.config)
        sched.generator = torch.Generator(device=self.device).manual_seed(seed)
        lat = initial_noise(seed, M, 1, self.shape, self.device).view(M, *self.shape)
        if method == 'smc':
            sched.hook = FlowSMC(lam, M, n_steps, seed, self.device, batch=1, s_max=sched.t_max)
            lat = lat * lam ** 0.5
        else:
            lam_end = default_lam_end(lam) if method == 'steer' else lam
            sched.hook = FlowSteer(lam, lam_end, M, hp.SPACING, 1, seed, self.device, s_max=sched.t_max)
        euler, self.pipe.scheduler = self.pipe.scheduler, sched
        self.nfe += M * n_steps
        try:
            out = self.pipe(prompt=[prompt] * M, num_inference_steps=n_steps, guidance_scale=hp.FLUX_GUIDANCE,
                            height=hp.SIZE, width=hp.SIZE, latents=lat.to(torch.bfloat16),
                            output_type='latent', max_sequence_length=512).images
        finally:
            self.pipe.scheduler = euler
        return out[0].float().view(1, *self.shape)

    def decode(self, lat):
        vae = self.pipe.vae
        lat = self.pipe._unpack_latents(lat.view(1, *self.shape), hp.SIZE, hp.SIZE, self.pipe.vae_scale_factor)
        img = vae.decode((lat.to(vae.dtype) / vae.config.scaling_factor) + vae.config.shift_factor).sample
        return self.pipe.image_processor.postprocess(img, output_type='pil')[0]


class SD3(Flux):
    """Stable Diffusion 3: classifier-free guidance, unpacked latents."""

    def __init__(self, path=hp.SD3_PATH, device='cuda'):
        self.device = device
        self.pipe = StableDiffusion3Pipeline.from_pretrained(path, torch_dtype=torch.float16).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        c = self.pipe.transformer.config.in_channels
        self.shape = (c, hp.SIZE // self.pipe.vae_scale_factor, hp.SIZE // self.pipe.vae_scale_factor)
        self.d = int(np.prod(self.shape))
        self.nfe = 0

    @torch.no_grad()
    def sample(self, prompt, method, lam, m=hp.M, steps=hp.STEPS, seed=0):
        M, n_steps = (1, m * steps) if method == 'tsr' else (m, steps)
        sched = SteerSDEScheduler.from_config(self.pipe.scheduler.config)
        sched.generator = torch.Generator(device=self.device).manual_seed(seed)
        lat = initial_noise(seed, M, 1, self.shape, self.device).view(M, *self.shape)
        if method == 'smc':
            sched.hook = FlowSMC(lam, M, n_steps, seed, self.device, batch=1, s_max=sched.t_max)
            lat = lat * lam ** 0.5
        else:
            lam_end = default_lam_end(lam) if method == 'steer' else lam
            sched.hook = FlowSteer(lam, lam_end, M, hp.SPACING, 1, seed, self.device, s_max=sched.t_max)
        euler, self.pipe.scheduler = self.pipe.scheduler, sched
        self.nfe += M * n_steps
        try:
            out = self.pipe(prompt=[prompt] * M, num_inference_steps=n_steps, guidance_scale=hp.GUIDANCE,
                            height=hp.SIZE, width=hp.SIZE, latents=lat.to(torch.float16),
                            output_type='latent').images
        finally:
            self.pipe.scheduler = euler
        return out[0].float().view(1, *self.shape)

    def decode(self, lat):
        vae = self.pipe.vae
        img = vae.decode((lat.view(1, *self.shape).to(vae.dtype) / vae.config.scaling_factor) + vae.config.shift_factor).sample
        return self.pipe.image_processor.postprocess(img, output_type='pil')[0]


MODELS = {'flux': Flux, 'sd3': SD3}
