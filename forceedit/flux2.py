"""Unified FLUX.2-klein (4B & 9B) backend shared by inference sessions, DSF training, and baselines."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from peft import LoraConfig, get_peft_model_state_dict
from safetensors.torch import save_file as save_safetensors

from .image_ops import pil_to_tensor, quantize_tensor_u8, tensor_to_pil
from .solvers import integrate_rectified_flow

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
    return sorted(
        name
        for name, mod in transformer.named_modules()
        if isinstance(mod, nn.Linear)
        and ("transformer_blocks." in name or "single_transformer_blocks." in name)
    )


def load_forceedit_lora(
    pipe,
    lora_path: str | Path,
    scale: float = 0.75,
    fuse: bool = True,
    subfolder: Optional[str] = None,
    weight_name: Optional[str] = None,
) -> None:
    """Load and optionally fuse a ForceEdit DSF LoRA checkpoint into any `Flux2KleinPipeline`.

    Accepts a local `.safetensors` file, a local checkpoint directory, or a Hugging Face Hub
    repository ID (e.g. `lora_path="ming0531/ForceEdit", subfolder="flux2_klein_9b"`).
    """
    raw = str(lora_path)
    path = Path(raw)
    load_kwargs = {"adapter_name": "forceedit"}
    if path.is_file():
        pipe.load_lora_weights(str(path.parent), weight_name=path.name, **load_kwargs)
    else:
        if subfolder:
            load_kwargs["subfolder"] = subfolder
        if weight_name:
            load_kwargs["weight_name"] = weight_name
        elif not path.exists():
            # Default filename on Hugging Face Hub repos such as ming0531/ForceEdit
            load_kwargs["weight_name"] = "pytorch_lora_weights.safetensors"
        pipe.load_lora_weights(raw, **load_kwargs)

    if fuse:
        # Fuse directly with lora_scale (do not pre-scale via set_adapters to avoid double scaling)
        pipe.fuse_lora(adapter_names=["forceedit"], lora_scale=float(scale))
        pipe.unload_lora_weights()
    else:
        pipe.set_adapters(["forceedit"], adapter_weights=[float(scale)])


def export_diffusers_lora(
    transformer: nn.Module,
    save_dir: str | Path,
    adapter_name: str = "default",
) -> Path:
    """Export PEFT LoRA weights in Diffusers format (`pytorch_lora_weights.safetensors`)."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    state_dict = get_peft_model_state_dict(transformer, adapter_name=adapter_name)
    # Diffusers loads these files with lora_alpha == rank (scaling 1.0). Fold any other PEFT scaling
    # (lora_alpha / r) into lora_B so a custom alpha survives export with the same effective strength.
    for mod_name, mod in transformer.named_modules():
        scaling = getattr(mod, "scaling", None)
        if not isinstance(scaling, dict) or adapter_name not in scaling:
            continue
        s = float(scaling[adapter_name])
        if s == 1.0:
            continue
        for key in (f"{mod_name}.lora_B.weight", f"{mod_name}.lora_B.{adapter_name}.weight"):
            if key in state_dict:
                state_dict[key] = state_dict[key].float() * s
    diffusers_sd = {
        (k if k.startswith("transformer.") else f"transformer.{k}"): v.detach().to(torch.bfloat16).contiguous().cpu()
        for k, v in state_dict.items()
    }
    out_path = save_dir / "pytorch_lora_weights.safetensors"
    save_safetensors(diffusers_sd, str(out_path))
    return out_path


class Flux2KleinBackend:
    """Single source of truth for FLUX.2-klein VAE encoding/decoding, Euler sampling, and DSF teacher/critic."""

    def __init__(
        self,
        pipe: Flux2KleinPipeline,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        base_teacher_model: Optional[str] = None,
        local_files_only: bool = False,
    ):
        self.pipe = pipe
        self.pipe.set_progress_bar_config(disable=True)
        self.device = torch.device(device) if device is not None else next(pipe.transformer.parameters()).device
        self.dtype = dtype if dtype is not None else next(pipe.transformer.parameters()).dtype
        self.base_teacher_model = base_teacher_model
        self.local_files_only = local_files_only

        self.vae = pipe.vae.to(self.device)
        self.vae.requires_grad_(False).eval()
        self.student: Flux2Transformer2DModel = pipe.transformer.to(self.device)

        self.bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(self.device, self.vae.dtype)
        self.bn_std = torch.sqrt(
            self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps
        ).to(self.device, self.vae.dtype)

        self.base_transformer: Optional[Flux2Transformer2DModel] = None
        self._prompt_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._sigma_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        self._unpack_takes_hw: Optional[bool] = None
        self.last_steps_run: int = 0
        self._te_on_gpu = (
            pipe.text_encoder is not None
            and next(pipe.text_encoder.parameters()).device.type == self.device.type
        )

    @classmethod
    def from_pretrained(
        cls,
        model_scale: str = "4b",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        student_model: Optional[str] = None,
        base_teacher_model: Optional[str] = None,
        load_text_encoder: bool = True,
        attach_student_lora: bool = False,
        student_lora_rank: int = 16,
        load_base_teacher: bool = False,
        aux_lora_rank: int = 16,
        local_files_only: bool = False,
    ) -> "Flux2KleinBackend":
        stu_id = student_model or DEFAULT_STUDENT_MODELS[model_scale]
        tea_id = base_teacher_model or DEFAULT_TEACHER_MODELS[model_scale]
        pipe = Flux2KleinPipeline.from_pretrained(stu_id, torch_dtype=dtype, local_files_only=local_files_only)
        pipe.transformer.requires_grad_(False)
        if load_text_encoder:
            pipe.text_encoder.to(device).requires_grad_(False).eval()
        else:
            pipe.text_encoder.to("cpu")

        backend = cls(pipe=pipe, device=device, dtype=dtype, base_teacher_model=tea_id, local_files_only=local_files_only)
        if attach_student_lora:
            backend.attach_student_lora(rank=student_lora_rank)
        if load_base_teacher:
            backend.load_base_teacher(aux_lora_rank=aux_lora_rank)
        return backend

    def load_lora(
        self,
        lora_path: str | Path,
        scale: float = 0.75,
        fuse: bool = True,
        subfolder: Optional[str] = None,
        weight_name: Optional[str] = None,
    ) -> None:
        load_forceedit_lora(
            self.pipe, lora_path, scale=scale, fuse=fuse, subfolder=subfolder, weight_name=weight_name
        )

    def attach_student_lora(self, rank: int = 16, alpha: Optional[int] = None, adapter_name: str = "default") -> None:
        cfg = LoraConfig(
            r=rank,
            lora_alpha=rank if alpha is None else alpha,
            init_lora_weights="gaussian",
            target_modules=discover_flux2_lora_targets(self.student),
        )
        self.student.add_adapter(cfg, adapter_name=adapter_name)
        self.student.set_adapter(adapter_name)
        for name, param in self.student.named_parameters():
            param.requires_grad = "lora_" in name
            if param.requires_grad:
                # Trainable LoRA weights stay in float32: bf16 rounds away AdamW steps of ~lr=4e-5
                # on lora_A (std 1/r). PEFT casts activations to the LoRA dtype and back internally.
                param.data = param.data.float()
        self.student._forceedit_fp32_lora = True
        self.student.to(self.device)

    def load_base_teacher(self, aux_lora_rank: int = 16) -> None:
        if not self.base_teacher_model:
            raise ValueError("`base_teacher_model` must be set to load the shared teacher/critic backbone.")
        base = Flux2Transformer2DModel.from_pretrained(
            self.base_teacher_model,
            subfolder="transformer",
            torch_dtype=self.dtype,
            local_files_only=self.local_files_only,
        )
        base.requires_grad_(False)
        cfg = LoraConfig(
            r=aux_lora_rank,
            lora_alpha=aux_lora_rank,
            init_lora_weights="gaussian",
            target_modules=discover_flux2_lora_targets(base),
        )
        base.add_adapter(cfg, adapter_name="aux")
        base.set_adapter("aux")
        for name, param in base.named_parameters():
            param.requires_grad = "lora_" in name
            if param.requires_grad:
                param.data = param.data.float()  # float32 aux-critic LoRA (see attach_student_lora)
        base._forceedit_fp32_lora = True
        self.base_transformer = base.to(self.device)

    def student_lora_params(self) -> List[nn.Parameter]:
        return [p for _, p in self.student.named_parameters() if p.requires_grad]

    def aux_lora_params(self) -> List[nn.Parameter]:
        assert self.base_transformer is not None
        return [p for _, p in self.base_transformer.named_parameters() if p.requires_grad]

    def offload_text_encoder(self) -> None:
        if self._te_on_gpu and self.pipe.text_encoder is not None:
            self.pipe.text_encoder.to("cpu")
            self._te_on_gpu = False
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_prompts_batch(self, prompts: Sequence[str], batch_size: int = 16) -> None:
        todo = list(dict.fromkeys(p for p in prompts if p not in self._prompt_cache))
        if not todo:
            return
        if not self._te_on_gpu:
            self.pipe.text_encoder.to(self.device)
            self._te_on_gpu = True
        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            prompt_embeds, text_ids = self.pipe.encode_prompt(prompt=chunk, device=self.device)
            embeds_cpu, ids_cpu = prompt_embeds.to(torch.bfloat16).cpu(), text_ids.cpu()
            batched_ids = ids_cpu.shape[0] == len(chunk)
            for j, prompt in enumerate(chunk):
                t_row = ids_cpu[j : j + 1].clone() if batched_ids else ids_cpu.clone()
                self._prompt_cache[prompt] = (embeds_cpu[j : j + 1].clone(), t_row)

    @torch.no_grad()
    def get_prompt_embeds(self, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        if prompt not in self._prompt_cache:
            self.encode_prompts_batch([prompt], batch_size=1)
        embeds_cpu, ids_cpu = self._prompt_cache[prompt]
        return embeds_cpu.to(self.device, non_blocking=True), ids_cpu.to(self.device, non_blocking=True)

    @torch.no_grad()
    def encode_image_packed(self, img_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast VAE encode returning `(grid, packed)` without recomputing static positional IDs."""
        z = self.vae.encode(img_tensor.to(self.device, self.vae.dtype)).latent_dist.mode()
        z_norm = (self.pipe._patchify_latents(z) - self.bn_mean) / self.bn_std
        packed = self.pipe._pack_latents(z_norm).to(self.dtype)
        return z_norm, packed

    @torch.no_grad()
    def encode_image(
        self, img_tensor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Encode `(B, 3, H, W)` in `[-1, 1]` -> `(grid, packed, latent_ids, cond_ids, h_lat, w_lat)`."""
        z_norm, packed = self.encode_image_packed(img_tensor)
        h_lat, w_lat = int(z_norm.shape[2]), int(z_norm.shape[3])
        latent_ids = self.pipe._prepare_latent_ids(z_norm).to(self.device)
        # diffusers' _prepare_image_ids handles one reference latent of batch 1; ids are identical across
        # the batch, so build them once and expand.
        cond_ids = self.pipe._prepare_image_ids([z_norm[:1]]).to(self.device)
        if z_norm.shape[0] > 1:
            cond_ids = cond_ids.expand(z_norm.shape[0], -1, -1)
        return z_norm, packed, latent_ids, cond_ids, h_lat, w_lat

    @torch.no_grad()
    def unpack_latents(
        self,
        packed: torch.Tensor,
        latent_ids: torch.Tensor,
        h_lat: int,
        w_lat: int,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Unpack `(B, N, C)` tokens -> `(B, C, h_lat, w_lat)` across diffusers versions."""
        x = packed.to(dtype) if (dtype is not None and packed.dtype != dtype) else packed
        takes_hw = getattr(self, "_unpack_takes_hw", None)
        if takes_hw is True:
            return self.pipe._unpack_latents_with_ids(x, latent_ids, h_lat, w_lat)
        if takes_hw is False:
            return self.pipe._unpack_latents_with_ids(x, latent_ids)
        try:
            out = self.pipe._unpack_latents_with_ids(x, latent_ids, h_lat, w_lat)
            self._unpack_takes_hw = True
            return out
        except TypeError:
            self._unpack_takes_hw = False
            return self.pipe._unpack_latents_with_ids(x, latent_ids)

    @torch.no_grad()
    def decode_packed(self, packed: torch.Tensor, latent_ids: torch.Tensor, h_lat: int, w_lat: int) -> torch.Tensor:
        """Decode packed `(B, N, 128)` tokens -> `(B, 3, H, W)` float tensor in `[-1, 1]`."""
        z_norm = self.unpack_latents(packed, latent_ids, h_lat, w_lat, dtype=self.vae.dtype)
        z = self.pipe._unpatchify_latents(z_norm * self.bn_std + self.bn_mean)
        return self.vae.decode(z, return_dict=False)[0].float().clamp(-1.0, 1.0)

    @torch.no_grad()
    def pixel_roundtrip_packed(
        self, packed: torch.Tensor, latent_ids: torch.Tensor, h_lat: int, w_lat: int
    ) -> torch.Tensor:
        """Simulate inter-turn pixel-space re-encoding: decode -> 8-bit quantize -> VAE encode."""
        img = self.decode_packed(packed, latent_ids, h_lat, w_lat)
        _, repacked = self.encode_image_packed(quantize_tensor_u8(img))
        return repacked

    def get_sigmas(self, image_seq_len: int, num_steps: int = 4) -> torch.Tensor:
        key = (int(image_seq_len), int(num_steps))
        cached = self._sigma_cache.get(key)
        if cached is not None and cached.device == self.device:
            return cached
        sigmas_np = np.linspace(1.0, 1.0 / num_steps, num_steps)
        mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_steps)
        self.pipe.scheduler.set_timesteps(sigmas=sigmas_np, mu=mu, device=self.device)
        sigmas = self.pipe.scheduler.sigmas.to(device=self.device, dtype=torch.float32)
        self._sigma_cache[key] = sigmas
        return sigmas

    def predict_velocity(
        self,
        transformer: Flux2Transformer2DModel,
        x_packed: torch.Tensor,
        latent_ids: torch.Tensor,
        sigma: torch.Tensor,
        cond_packed: torch.Tensor,
        cond_ids: torch.Tensor,
        prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
        img_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = torch.cat([x_packed, cond_packed], dim=1).to(self.dtype)
        ids = img_ids if img_ids is not None else torch.cat([latent_ids, cond_ids], dim=1)
        # Transformers carrying float32 trainable LoRA run under bf16 autocast: matmuls stay in bf16
        # (fast) while AdamW keeps exact float32 master weights. Fused inference models are untouched.
        use_autocast = getattr(transformer, "_forceedit_fp32_lora", False) and hidden_states.device.type == "cuda"
        with torch.autocast("cuda", dtype=self.dtype, enabled=use_autocast):
            out = transformer(
                hidden_states=hidden_states,
                timestep=sigma.to(self.dtype),
                guidance=None,
                encoder_hidden_states=prompt_embeds.to(self.dtype),
                txt_ids=text_ids,
                img_ids=ids,
                return_dict=False,
            )[0]
        return out[:, : x_packed.shape[1]]

    def predict_aux_velocity(
        self,
        x_tau: torch.Tensor,
        latent_ids: torch.Tensor,
        sigma_tau: torch.Tensor,
        z0_packed: torch.Tensor,
        cond_ids: torch.Tensor,
        prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
    ) -> torch.Tensor:
        assert self.base_transformer is not None
        self.base_transformer.enable_adapters()
        self.base_transformer.set_adapter("aux")
        return self.predict_velocity(
            self.base_transformer, x_tau, latent_ids, sigma_tau, z0_packed, cond_ids, prompt_embeds, text_ids
        )

    @torch.no_grad()
    def sample_euler(
        self,
        cond_packed: torch.Tensor,
        latent_ids: torch.Tensor,
        cond_ids: torch.Tensor,
        prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
        num_steps: int = 4,
        seed: int = 42,
        solver: str = "euler",
        early_stop_tol: float = 0.0,
        min_steps: int = 2,
        img_ids: Optional[torch.Tensor] = None,
        z_anchor: Optional[torch.Tensor] = None,
        beta_flow: float = 0.0,
        live_mask_fn: Optional[Callable[[torch.Tensor], Tuple[Optional[torch.Tensor], bool]]] = None,
    ) -> torch.Tensor:
        bsz, n_tgt, _ = latent_ids.shape
        ch = cond_packed.shape[2]
        sigmas = self.get_sigmas(image_seq_len=n_tgt, num_steps=num_steps)
        ids = img_ids if img_ids is not None else torch.cat([latent_ids, cond_ids], dim=1)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        x0 = torch.randn((bsz, n_tgt, ch), device=self.device, dtype=torch.float32, generator=gen)

        def _vel(x_k: torch.Tensor, s_k: torch.Tensor) -> torch.Tensor:
            return self.predict_velocity(
                self.student,
                x_k.to(self.dtype),
                latent_ids,
                s_k.expand(bsz),
                cond_packed,
                cond_ids,
                prompt_embeds,
                text_ids,
                img_ids=ids,
            )

        x_out, steps_run = integrate_rectified_flow(
            velocity_fn=_vel,
            x0=x0,
            sigmas=sigmas,
            solver=solver,
            early_stop_tol=early_stop_tol,
            min_steps=min_steps,
            z_anchor=z_anchor,
            beta_flow=beta_flow,
            live_mask_fn=live_mask_fn,
        )
        self.last_steps_run = steps_run
        return x_out.to(self.dtype)

    @torch.no_grad()
    def run_chain(
        self,
        source_pil: Image.Image,
        instructions: Sequence[str],
        width: int = 512,
        height: int = 512,
        num_steps: int = 4,
        seed: int = 42,
        passing: str = "pixel",
        pixel_roundtrip: Optional[bool] = None,
    ) -> List[Image.Image]:
        """Run a multi-turn chain without PAB anchoring (vanilla or DSF-only).

        Args:
            passing: `"pixel"` (default pixel re-encoding) or `"latent"` (closed latent-only).
            pixel_roundtrip: Optional deprecated alias synced with `passing`.
        """
        if passing not in ("pixel", "latent"):
            raise ValueError(f"Unsupported passing mode '{passing}'; expected 'pixel' or 'latent'.")
        use_pixel = (passing == "pixel") if pixel_roundtrip is None else bool(pixel_roundtrip)
        img0 = pil_to_tensor(source_pil, width, height, self.device, self.vae.dtype)
        _, cur_packed, latent_ids, cond_ids, h_lat, w_lat = self.encode_image(img0)
        img_ids = torch.cat([latent_ids, cond_ids], dim=1)
        frames = [tensor_to_pil(img0)]
        for idx, inst in enumerate(instructions):
            prompt_embeds, text_ids = self.get_prompt_embeds(inst)
            out_packed = self.sample_euler(
                cur_packed, latent_ids, cond_ids, prompt_embeds, text_ids, num_steps=num_steps, seed=seed + idx * 1009, img_ids=img_ids
            )
            out_tensor = self.decode_packed(out_packed, latent_ids, h_lat, w_lat)
            out_q = quantize_tensor_u8(out_tensor)
            out_pil = tensor_to_pil(out_q)
            frames.append(out_pil)
            if idx + 1 < len(instructions):
                if use_pixel:
                    _, cur_packed = self.encode_image_packed(out_q.to(self.vae.dtype))
                else:
                    cur_packed = out_packed
        return frames
