"""Drop-in ForceEdit multi-turn editing session for `diffusers.Flux2KleinPipeline`."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from PIL import Image
import torch

from .config import PABConfig
from .flux2 import Flux2KleinBackend
from .image_ops import pil_to_tensor, quantize_tensor_u8, tensor_to_pil
from .pab import ProgressiveAnchorCanvas


class ForceEditSession:
    """Zero-extra-token Progressive Anchor Blending session wrapping `Flux2KleinPipeline`.

    Works out of the box in training-free PAB-only mode, or in full ForceEdit mode
    after loading a DSF LoRA via `load_forceedit_lora(pipe, lora_path)`.
    """

    def __init__(
        self,
        pipe,
        source_pil: Image.Image,
        width: Optional[int] = None,
        height: Optional[int] = None,
        pab_config: Optional[PABConfig] = None,
        return_original_size: bool = False,
    ):
        self.backend = Flux2KleinBackend(pipe=pipe)
        self.cfg = pab_config or PABConfig()
        self.return_original_size = bool(return_original_size)

        self.orig_size = source_pil.size
        w = width if width is not None else (self.orig_size[0] // 16) * 16
        h = height if height is not None else (self.orig_size[1] // 16) * 16
        if w % 16 != 0 or h % 16 != 0:
            raise ValueError(f"width ({w}) and height ({h}) must be divisible by 16.")
        self.width, self.height = int(w), int(h)

        img0 = pil_to_tensor(source_pil, self.width, self.height, self.backend.device, self.backend.vae.dtype)
        (
            self.cur_grid,
            self.cur_packed,
            self.latent_ids,
            _,
            self.h_lat,
            self.w_lat,
        ) = self.backend.encode_image(img0)
        self.cur_pil = tensor_to_pil(img0)
        self.turn_idx = 0

        self.canvas = ProgressiveAnchorCanvas(
            z0_packed=self.cur_packed,
            height=self.height,
            width=self.width,
            h_lat=self.h_lat,
            w_lat=self.w_lat,
            config=self.cfg,
            init_tensor=img0,
        )

    @property
    def reset_turns(self) -> List[int]:
        """1-based turn indices where the global-edit reset gate fired."""
        return list(self.canvas.reset_turns)

    @torch.no_grad()
    def step(
        self,
        prompt: Optional[str] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        text_ids: Optional[torch.Tensor] = None,
        refs: Sequence[Image.Image] = (),
        external_edit_mask: Optional[np.ndarray] = None,
        num_inference_steps: int = 4,
        seed: int = 42,
    ) -> Image.Image:
        """Execute one anchored edit turn and update the progressive anchor."""
        if prompt_embeds is None:
            if prompt is None:
                raise ValueError("Provide either `prompt` or `prompt_embeds`.")
            pe, ti = self.backend.pipe.encode_prompt(prompt=prompt, device=self.backend.device)
        else:
            pe = prompt_embeds.to(device=self.backend.device, dtype=self.backend.dtype)
            ti = (
                text_ids.to(self.backend.device)
                if text_ids is not None
                else self.backend.pipe._prepare_text_ids(pe).to(self.backend.device)
            )

        anchored_packed = self.canvas.blend_conditioning(self.cur_packed, self.turn_idx)

        cond_grids = [self.cur_grid]
        cond_packed_list = [anchored_packed]
        for ref_im in refs:
            rw = max(16, (ref_im.size[0] // 16) * 16)
            rh = max(16, (ref_im.size[1] // 16) * 16)
            ref_t = pil_to_tensor(ref_im, rw, rh, self.backend.device, self.backend.vae.dtype)
            ref_grid, ref_packed, _, _, _, _ = self.backend.encode_image(ref_t)
            cond_grids.append(ref_grid)
            cond_packed_list.append(ref_packed)

        cond_packed = torch.cat(cond_packed_list, dim=1)
        cond_ids = self.backend.pipe._prepare_image_ids(cond_grids).to(self.backend.device)

        out_packed = self.backend.sample_euler(
            cond_packed=cond_packed,
            latent_ids=self.latent_ids,
            cond_ids=cond_ids,
            pe=pe,
            ti=ti,
            num_steps=int(num_inference_steps),
            seed=int(seed),
        )
        out_tensor = self.backend.decode_packed(out_packed, self.latent_ids, self.h_lat, self.w_lat)

        # Bit-exact 8-bit quantization directly on GPU avoids CPU PIL->numpy->GPU bounce
        out_q = quantize_tensor_u8(out_tensor)
        if self.cfg.pixel_roundtrip:
            next_grid, next_packed, _, _, _, _ = self.backend.encode_image(out_q.to(self.backend.vae.dtype))
        else:
            next_packed = out_packed
            next_grid = self.backend.pipe._unpack_latents_with_ids(
                out_packed.to(self.backend.vae.dtype), self.latent_ids, self.h_lat, self.w_lat
            )

        out_pil = tensor_to_pil(out_q)

        self.canvas.commit_turn(
            turn_num=self.turn_idx + 1,
            z_prev=self.cur_packed,
            z_cur=next_packed,
            prev_pil=self.cur_pil,
            cur_pil=out_pil,
            external_edit_mask=external_edit_mask,
            cur_tensor=out_q,
        )

        self.cur_grid = next_grid
        self.cur_packed = next_packed
        self.cur_pil = out_pil
        self.turn_idx += 1

        if self.return_original_size and out_pil.size != self.orig_size:
            return out_pil.resize(self.orig_size, Image.LANCZOS)
        return out_pil

    @torch.no_grad()
    def run_chain(
        self,
        instructions: Sequence[str],
        num_inference_steps: int = 4,
        seed: int = 42,
    ) -> List[Image.Image]:
        """Run a full sequence of instructions, returning `[I_0, I_1, ..., I_E]`."""
        frames = [self.cur_pil]
        for idx, inst in enumerate(instructions):
            frames.append(
                self.step(prompt=inst, num_inference_steps=num_inference_steps, seed=seed + idx * 1009)
            )
        return frames
