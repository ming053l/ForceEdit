"""Differentiable FLUX.2-klein (4B & 9B) engine for ForceEdit DSF training and PAB inference.

Matches `diffusers.Flux2KleinPipeline` on 4-step distilled inference while exposing:
  - Pixel-space re-encoded multi-turn self-forcing rollouts
  - Shared frozen FLUX.2-klein-base backbone toggled between guided Teacher (adapters off)
    and trainable Auxiliary Critic (LoRA enabled)
  - Standard Diffusers-compatible LoRA export (`pytorch_lora_weights.safetensors`)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from peft import LoraConfig, get_peft_model_state_dict
from safetensors.torch import save_file as save_safetensors

DEFAULT_STUDENT_MODELS = {
    "4b": "black-forest-labs/FLUX.2-klein-4B",
    "9b": "black-forest-labs/FLUX.2-klein-9B",
}
DEFAULT_TEACHER_MODELS = {
    "4b": "black-forest-labs/FLUX.2-klein-base-4B",
    "9b": "black-forest-labs/FLUX.2-klein-base-9B",
}


def discover_flux2_lora_targets(transformer: nn.Module) -> List[str]:
    """Return all linear projections inside Flux2Transformer2DModel double & single blocks."""
    targets = []
    for name, mod in transformer.named_modules():
        if isinstance(mod, nn.Linear) and (
            "transformer_blocks." in name or "single_transformer_blocks." in name
        ):
            targets.append(name)
    return sorted(targets)


def pil_to_m11(
    img: Image.Image,
    width: int,
    height: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Aspect-preserving center-crop resize to `(width, height)` normalized to `[-1, 1]`."""
    img = img.convert("RGB")
    w0, h0 = img.size
    if (w0, h0) != (width, height):
        scale = max(width / w0, height / h0)
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        img = img.resize((nw, nh), Image.LANCZOS)
        left, top = max(0, (nw - width) // 2), max(0, (nh - height) // 2)
        img = img.crop((left, top, left + width, top + height))
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)


def m11_to_pil(t: torch.Tensor) -> Image.Image:
    x = t[0].detach().float().clamp(-1.0, 1.0)
    arr = ((x.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def export_diffusers_lora(
    transformer: nn.Module,
    save_dir: str | Path,
    adapter_name: str = "default",
) -> Path:
    """Export PEFT LoRA weights loadable by `pipe.load_lora_weights(save_dir)`."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    sd = get_peft_model_state_dict(transformer, adapter_name=adapter_name)
    diffusers_sd = {}
    for k, v in sd.items():
        new_k = k if k.startswith("transformer.") else f"transformer.{k}"
        diffusers_sd[new_k] = v.detach().to(torch.bfloat16).contiguous().cpu()
    out_path = save_dir / "pytorch_lora_weights.safetensors"
    save_safetensors(diffusers_sd, str(out_path))
    return out_path


class Flux2ForceEditEngine:
    """Manages FLUX.2-klein student + optional shared base teacher/critic on a single GPU."""

    def __init__(
        self,
        model_scale: str = "4b",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        load_base_teacher: bool = False,
        student_lora_rank: int = 16,
        aux_lora_rank: int = 16,
        attach_student_lora: bool = False,
        load_text_encoder: bool = True,
        student_model: Optional[str] = None,
        base_teacher_model: Optional[str] = None,
        local_files_only: bool = False,
    ):
        self.model_scale = model_scale
        self.device = torch.device(device)
        self.dtype = dtype
        self.local_files_only = local_files_only
        self.student_model = student_model or DEFAULT_STUDENT_MODELS[model_scale]
        self.base_teacher_model = base_teacher_model or DEFAULT_TEACHER_MODELS[model_scale]

        self.pipe = Flux2KleinPipeline.from_pretrained(
            self.student_model,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        )
        self.pipe.set_progress_bar_config(disable=True)

        self.vae = self.pipe.vae.to(self.device)
        self.vae.requires_grad_(False)
        self.vae.eval()

        self.bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(self.device, dtype)
        self.bn_std = torch.sqrt(
            self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps
        ).to(self.device, dtype)

        self.student: Flux2Transformer2DModel = self.pipe.transformer
        self.student.requires_grad_(False)
        self.has_student_lora = False
        if attach_student_lora:
            self.attach_student_lora(rank=student_lora_rank, alpha=student_lora_rank)
        self.student.to(self.device)

        if load_text_encoder:
            self.pipe.text_encoder.to(self.device)
            self.pipe.text_encoder.requires_grad_(False)
            self.pipe.text_encoder.eval()
            self._te_on_gpu = True
        else:
            self.pipe.text_encoder.to("cpu")
            self._te_on_gpu = False

        self.base_transformer: Optional[Flux2Transformer2DModel] = None
        if load_base_teacher:
            self.load_base_teacher(aux_lora_rank=aux_lora_rank)

        self._prompt_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    def load_forceedit_lora(self, lora_path: str | Path, scale: float = 0.75, fuse: bool = True) -> None:
        """Load a trained ForceEdit DSF LoRA checkpoint (optionally fusing at zero latency)."""
        p = Path(lora_path)
        if p.is_file():
            self.pipe.load_lora_weights(str(p.parent), weight_name=p.name, adapter_name="forceedit")
        else:
            self.pipe.load_lora_weights(str(p), adapter_name="forceedit")
        self.pipe.set_adapters(["forceedit"], adapter_weights=[float(scale)])
        if fuse:
            self.pipe.fuse_lora(lora_scale=float(scale))
            self.pipe.unload_lora_weights()

    def attach_student_lora(self, rank: int = 16, alpha: Optional[int] = None, adapter_name: str = "default") -> None:
        if alpha is None:
            alpha = rank
        targets = discover_flux2_lora_targets(self.student)
        cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            init_lora_weights="gaussian",
            target_modules=targets,
        )
        self.student.add_adapter(cfg, adapter_name=adapter_name)
        self.student.set_adapter(adapter_name)
        for name, param in self.student.named_parameters():
            param.requires_grad = "lora_" in name
        self.has_student_lora = True

    def load_base_teacher(self, aux_lora_rank: int = 16) -> None:
        """Load the undistilled base transformer once; share between Teacher and Auxiliary Critic."""
        base = Flux2Transformer2DModel.from_pretrained(
            self.base_teacher_model,
            subfolder="transformer",
            torch_dtype=self.dtype,
            local_files_only=self.local_files_only,
        )
        base.requires_grad_(False)
        targets = discover_flux2_lora_targets(base)
        cfg = LoraConfig(
            r=aux_lora_rank,
            lora_alpha=aux_lora_rank,
            init_lora_weights="gaussian",
            target_modules=targets,
        )
        base.add_adapter(cfg, adapter_name="aux")
        base.set_adapter("aux")
        for name, param in base.named_parameters():
            param.requires_grad = "lora_" in name
        base.to(self.device)
        self.base_transformer = base

    def student_lora_params(self) -> List[nn.Parameter]:
        return [p for _, p in self.student.named_parameters() if p.requires_grad]

    def aux_lora_params(self) -> List[nn.Parameter]:
        assert self.base_transformer is not None
        return [p for _, p in self.base_transformer.named_parameters() if p.requires_grad]

    def offload_text_encoder(self) -> None:
        if self._te_on_gpu:
            self.pipe.text_encoder.to("cpu")
            self._te_on_gpu = False
            torch.cuda.empty_cache()

    def ensure_text_encoder_on_gpu(self) -> None:
        if not self._te_on_gpu:
            self.pipe.text_encoder.to(self.device)
            self._te_on_gpu = True

    @torch.no_grad()
    def encode_prompts_batch(self, prompts: Sequence[str], batch_size: int = 16) -> None:
        """Pre-encode unique prompts into CPU bf16 cache so the text encoder can be offloaded."""
        todo = []
        seen = set()
        for p in prompts:
            if p not in seen and p not in self._prompt_cache:
                seen.add(p)
                todo.append(p)
        if not todo:
            return
        self.ensure_text_encoder_on_gpu()
        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            pe, ti = self.pipe.encode_prompt(prompt=chunk, device=self.device)
            pe_cpu = pe.to(torch.bfloat16).cpu()
            ti_cpu = ti.cpu()
            for j, pr in enumerate(chunk):
                self._prompt_cache[pr] = (pe_cpu[j : j + 1].clone(), ti_cpu[j : j + 1].clone())
            del pe, ti, pe_cpu, ti_cpu

    @torch.no_grad()
    def get_prompt_embeds(self, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        if prompt not in self._prompt_cache:
            self.encode_prompts_batch([prompt], batch_size=1)
        pe_cpu, ti_cpu = self._prompt_cache[prompt]
        return pe_cpu.to(self.device, non_blocking=True), ti_cpu.to(self.device, non_blocking=True)

    @torch.no_grad()
    def encode_image_to_packed(
        self, img_m11: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Encode `(B, 3, H, W)` in `[-1, 1]` -> `(packed, latent_ids, cond_ids, h_lat, w_lat)`."""
        z = self.vae.encode(img_m11.to(self.device, self.vae.dtype)).latent_dist.mode()
        z = self.pipe._patchify_latents(z)
        z_norm = (z - self.bn_mean) / self.bn_std
        h_lat, w_lat = z_norm.shape[2], z_norm.shape[3]
        latent_ids = self.pipe._prepare_latent_ids(z_norm).to(self.device)
        image_ids = self.pipe._prepare_image_ids([z_norm]).to(self.device)
        packed = self.pipe._pack_latents(z_norm).to(self.dtype)
        return packed, latent_ids, image_ids, h_lat, w_lat

    @torch.no_grad()
    def decode_packed_to_m11(
        self, packed: torch.Tensor, latent_ids: torch.Tensor, h_lat: int, w_lat: int
    ) -> torch.Tensor:
        """Decode packed `(B, N, 128)` -> `(B, 3, H, W)` in `[-1, 1]`."""
        z_norm = self.pipe._unpack_latents_with_ids(packed.to(self.vae.dtype), latent_ids, h_lat, w_lat)
        z = z_norm * self.bn_std.to(z_norm.dtype) + self.bn_mean.to(z_norm.dtype)
        z = self.pipe._unpatchify_latents(z)
        img = self.vae.decode(z, return_dict=False)[0]
        return img.float().clamp(-1.0, 1.0)

    @torch.no_grad()
    def vae_roundtrip_packed(
        self, packed: torch.Tensor, latent_ids: torch.Tensor, h_lat: int, w_lat: int
    ) -> torch.Tensor:
        """Exact inter-turn pixel-space re-encoding: decode -> 8-bit quantization -> VAE encode."""
        img = self.decode_packed_to_m11(packed, latent_ids, h_lat, w_lat)
        img_q = (((img + 1.0) * 127.5).round().clamp(0, 255) / 127.5) - 1.0
        z = self.vae.encode(img_q.to(self.device, self.vae.dtype)).latent_dist.mode()
        z = self.pipe._patchify_latents(z)
        z_norm = (z - self.bn_mean) / self.bn_std
        return self.pipe._pack_latents(z_norm).to(self.dtype)

    def get_sigmas(self, image_seq_len: int, num_steps: int = 4) -> torch.Tensor:
        sigmas_np = np.linspace(1.0, 1.0 / num_steps, num_steps)
        mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_steps)
        self.pipe.scheduler.set_timesteps(sigmas=sigmas_np, mu=mu, device=self.device)
        return self.pipe.scheduler.sigmas.to(device=self.device, dtype=torch.float32)

    def predict_velocity(
        self,
        transformer: Flux2Transformer2DModel,
        x_packed: torch.Tensor,
        latent_ids: torch.Tensor,
        sigma: torch.Tensor,
        cond_packed: torch.Tensor,
        cond_ids: torch.Tensor,
        pe: torch.Tensor,
        ti: torch.Tensor,
    ) -> torch.Tensor:
        hs = torch.cat([x_packed, cond_packed], dim=1).to(self.dtype)
        img_ids = torch.cat([latent_ids, cond_ids], dim=1)
        out = transformer(
            hidden_states=hs,
            timestep=sigma.to(self.dtype),
            guidance=None,
            encoder_hidden_states=pe.to(self.dtype),
            txt_ids=ti,
            img_ids=img_ids,
            return_dict=False,
        )[0]
        return out[:, : x_packed.shape[1]]

    def aux_velocity(
        self,
        x_tau: torch.Tensor,
        latent_ids: torch.Tensor,
        sigma_tau: torch.Tensor,
        i0_packed: torch.Tensor,
        cond_ids: torch.Tensor,
        pe_h: torch.Tensor,
        ti_h: torch.Tensor,
    ) -> torch.Tensor:
        assert self.base_transformer is not None
        self.base_transformer.enable_adapters()
        self.base_transformer.set_adapter("aux")
        return self.predict_velocity(
            self.base_transformer, x_tau, latent_ids, sigma_tau, i0_packed, cond_ids, pe_h, ti_h
        )

    @torch.no_grad()
    def edit_once_packed(
        self,
        cond_packed: torch.Tensor,
        latent_ids: torch.Tensor,
        cond_ids: torch.Tensor,
        pe: torch.Tensor,
        ti: torch.Tensor,
        num_steps: int = 4,
        seed: int = 42,
    ) -> torch.Tensor:
        bsz, n_tgt, _ = latent_ids.shape
        ch = cond_packed.shape[2]
        sigmas = self.get_sigmas(image_seq_len=n_tgt, num_steps=num_steps)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        x = torch.randn((bsz, n_tgt, ch), device=self.device, dtype=torch.float32, generator=gen)
        for k in range(num_steps):
            s_cur, s_nxt = sigmas[k], sigmas[k + 1]
            v = self.predict_velocity(
                self.student,
                x.to(self.dtype),
                latent_ids,
                s_cur.expand(bsz),
                cond_packed,
                cond_ids,
                pe,
                ti,
            )
            x = x + (s_nxt - s_cur) * v.float()
        return x.to(self.dtype)

    @torch.no_grad()
    def run_chain_inference(
        self,
        source_pil: Image.Image,
        instructions: Sequence[str],
        width: int = 512,
        height: int = 512,
        num_steps: int = 4,
        seed: int = 42,
        pixel_roundtrip: bool = True,
    ) -> List[Image.Image]:
        """Run a standard (vanilla or LoRA-only) multi-turn editing chain."""
        img0_m11 = pil_to_m11(source_pil, width, height, self.device, self.vae.dtype)
        cur_packed, latent_ids, cond_ids, h_lat, w_lat = self.encode_image_to_packed(img0_m11)
        frames = [m11_to_pil(img0_m11)]
        for idx, inst in enumerate(instructions):
            pe, ti = self.get_prompt_embeds(inst)
            out_packed = self.edit_once_packed(
                cur_packed, latent_ids, cond_ids, pe, ti, num_steps=num_steps, seed=seed + idx * 1009
            )
            out_pil = m11_to_pil(self.decode_packed_to_m11(out_packed, latent_ids, h_lat, w_lat))
            frames.append(out_pil)
            if idx + 1 < len(instructions):
                if pixel_roundtrip:
                    next_m11 = pil_to_m11(out_pil, width, height, self.device, self.vae.dtype)
                    cur_packed, _, _, _, _ = self.encode_image_to_packed(next_m11)
                else:
                    cur_packed = out_packed
        return frames
