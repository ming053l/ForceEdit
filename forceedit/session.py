"""Drop-in ForceEdit multi-turn editing session for `diffusers.Flux2KleinPipeline`."""
from __future__ import annotations

from collections import OrderedDict
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

from .config import PABConfig
from .flux2 import Flux2KleinBackend
from .image_ops import pil_to_tensor, quantize_tensor_u8, tensor_to_pil
from .pab import ProgressiveAnchor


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
        prompt_cache_size: int = 64,
    ):
        self.backend = Flux2KleinBackend(pipe=pipe)
        self.cfg = pab_config or PABConfig()
        self.return_original_size = bool(return_original_size)
        self._prompt_cache_size = max(0, int(prompt_cache_size))
        self._prompt_lru: OrderedDict[str, Tuple[torch.Tensor, torch.Tensor]] = OrderedDict()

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
            self._single_cond_ids,
            self.h_lat,
            self.w_lat,
        ) = self.backend.encode_image(img0)
        self._single_img_ids = torch.cat([self.latent_ids, self._single_cond_ids], dim=1)
        self.cur_pil = tensor_to_pil(img0)
        self.turn_idx = 0

        self.anchor = ProgressiveAnchor(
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
        return list(self.anchor.reset_turns)

    def _encode_prompt_cached(self, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """LRU-cached prompt encoding (stores compact CPU bf16 embeddings to avoid extra VRAM)."""
        if self._prompt_cache_size > 0 and prompt in self._prompt_lru:
            self._prompt_lru.move_to_end(prompt)
            embeds_cpu, ids_cpu = self._prompt_lru[prompt]
            return (
                embeds_cpu.to(device=self.backend.device, dtype=self.backend.dtype, non_blocking=True),
                ids_cpu.to(device=self.backend.device, non_blocking=True),
            )
        prompt_embeds, text_ids = self.backend.pipe.encode_prompt(prompt=prompt, device=self.backend.device)
        if self._prompt_cache_size > 0:
            self._prompt_lru[prompt] = (prompt_embeds.detach().to(torch.bfloat16).cpu(), text_ids.detach().cpu())
            if len(self._prompt_lru) > self._prompt_cache_size:
                self._prompt_lru.popitem(last=False)
        return prompt_embeds, text_ids

    @torch.no_grad()
    def decode_current(self) -> Image.Image:
        """Decode the current latent state on demand (useful after lazy latent-pass turns)."""
        out_tensor = self.backend.decode_packed(self.cur_packed, self.latent_ids, self.h_lat, self.w_lat)
        out_pil = tensor_to_pil(quantize_tensor_u8(out_tensor))
        self.cur_pil = out_pil
        if self.return_original_size and out_pil.size != self.orig_size:
            return out_pil.resize(self.orig_size, Image.LANCZOS)
        return out_pil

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
        solver: str = "euler",
        early_stop_tol: float = 0.0,
        min_steps: int = 2,
        decode_output: bool = True,
    ) -> Optional[Image.Image]:
        """Execute one anchored edit turn and update the progressive anchor.

        When `detector="latent"`, `pixel_roundtrip=False`, and `decode_output=False`, intermediate
        VAE decoding is skipped completely (call `decode_current()` at the end of the chain).
        """
        if prompt_embeds is None:
            if prompt is None:
                raise ValueError("Provide either `prompt` or `prompt_embeds`.")
            prompt_embeds_dev, text_ids_dev = self._encode_prompt_cached(prompt)
        else:
            prompt_embeds_dev = prompt_embeds.to(device=self.backend.device, dtype=self.backend.dtype)
            text_ids_dev = (
                text_ids.to(self.backend.device)
                if text_ids is not None
                else self.backend.pipe._prepare_text_ids(prompt_embeds_dev).to(self.backend.device)
            )

        anchored_packed = self.anchor.blend_conditioning(self.cur_packed, self.turn_idx)

        if not refs:
            cond_packed = anchored_packed
            cond_ids = self._single_cond_ids
            img_ids = self._single_img_ids
        else:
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
            img_ids = torch.cat([self.latent_ids, cond_ids], dim=1)

        out_packed = self.backend.sample_euler(
            cond_packed=cond_packed,
            latent_ids=self.latent_ids,
            cond_ids=cond_ids,
            prompt_embeds=prompt_embeds_dev,
            text_ids=text_ids_dev,
            num_steps=int(num_inference_steps),
            seed=int(seed),
            solver=solver,
            early_stop_tol=early_stop_tol,
            min_steps=min_steps,
            img_ids=img_ids,
        )

        # Zero-decode fast path when latent detector + latent pass + lazy decode are all active
        need_decode = (
            decode_output
            or self.cfg.pixel_roundtrip
            or self.cfg.detector == "lab"
            or external_edit_mask is not None
        )

        if not need_decode:
            next_packed = out_packed
            next_grid = self.backend.pipe._unpack_latents_with_ids(
                out_packed.to(self.backend.vae.dtype), self.latent_ids, self.h_lat, self.w_lat
            )
            self.anchor.commit_turn(
                turn_num=self.turn_idx + 1,
                z_prev=self.cur_packed,
                z_cur=next_packed,
            )
            self.cur_grid = next_grid
            self.cur_packed = next_packed
            self.turn_idx += 1
            return None

        out_tensor = self.backend.decode_packed(out_packed, self.latent_ids, self.h_lat, self.w_lat)
        out_q = quantize_tensor_u8(out_tensor)
        if self.cfg.pixel_roundtrip:
            next_grid, next_packed, _, _, _, _ = self.backend.encode_image(out_q.to(self.backend.vae.dtype))
        else:
            next_packed = out_packed
            next_grid = self.backend.pipe._unpack_latents_with_ids(
                out_packed.to(self.backend.vae.dtype), self.latent_ids, self.h_lat, self.w_lat
            )

        out_pil = tensor_to_pil(out_q)

        self.anchor.commit_turn(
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
        solver: str = "euler",
        early_stop_tol: float = 0.0,
        min_steps: int = 2,
        decode_intermediate: bool = True,
    ) -> List[Image.Image]:
        """Run a full sequence of instructions.

        With `decode_intermediate=True` (default), returns `[I_0, I_1, ..., I_E]`.
        With `decode_intermediate=False` (in latent-pass mode), skips intermediate VAE decodes
        and returns `[I_0, I_E]`.
        """
        frames = [self.cur_pil]
        n = len(instructions)
        for idx, inst in enumerate(instructions):
            is_last = idx == n - 1
            im = self.step(
                prompt=inst,
                num_inference_steps=num_inference_steps,
                seed=seed + idx * 1009,
                solver=solver,
                early_stop_tol=early_stop_tol,
                min_steps=min_steps,
                decode_output=decode_intermediate or is_last,
            )
            if im is not None:
                frames.append(im)
        return frames
