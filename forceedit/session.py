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
        if w <= 0 or h <= 0:
            raise ValueError(f"Source image {self.orig_size} is too small; width and height must be >= 16.")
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
        self._anc_pil: Optional[Image.Image] = None
        self._anc_q: Optional[torch.Tensor] = None  # quantized tensor of the cached `_anc_pil` frame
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
    def passing(self) -> str:
        """Active inter-turn passing regime (`'pixel'` or `'latent'`)."""
        return self.cfg.passing

    def _pab_enabled(self) -> bool:
        return bool(self.cfg.adaptive_lambda or self.cfg.lambda_anchor > 0.0 or self.cfg.beta_flow > 0.0)

    def _use_latent_anchor_commit(self) -> bool:
        return (
            self.cfg.passing == "latent"
            and self.cfg.latent_anchor_commit
            and self._pab_enabled()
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

        - Under `passing="pixel"` (default), outputs cross an 8-bit pixel re-encoding boundary
          (`decode -> uint8 -> encode`) every turn.
        - Under `passing="latent"` (`ForceEdit*`), latents stay inside the VAE space with zero
          inter-turn VAE re-encoding; untouched tokens preserve the clean progressive anchor
          losslessly (and with `detector="latent"` + `decode_output=False`, intermediate VAE
          decoding is skipped completely until `decode_current()` is called).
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

        use_blended_flow = self.cfg.beta_flow > 0.0 and int(num_inference_steps) >= 2
        live_mask_fn = None
        if use_blended_flow:
            def _live_mask_fn(x0_hat: torch.Tensor) -> Tuple[Optional[torch.Tensor], bool]:
                if self.cfg.detector == "latent":
                    return self.anchor.estimate_live_mask(z_prev=self.cur_packed, z_est=x0_hat)
                est_q = quantize_tensor_u8(
                    self.backend.decode_packed(x0_hat.to(self.backend.dtype), self.latent_ids, self.h_lat, self.w_lat)
                )
                return self.anchor.estimate_live_mask(
                    z_prev=self.cur_packed,
                    z_est=x0_hat,
                    est_tensor=est_q,
                )

            live_mask_fn = _live_mask_fn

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
            z_anchor=self.anchor.z_anchor if use_blended_flow else None,
            beta_flow=self.cfg.beta_flow if use_blended_flow else 0.0,
            live_mask_fn=live_mask_fn,
        )

        # Zero-decode fast path when latent detector + closed latent passing + lazy decode are all active
        use_pab = self._pab_enabled()
        need_decode = (
            decode_output
            or self.cfg.passing == "pixel"
            or (use_pab and self.cfg.detector == "lab")
            or external_edit_mask is not None
        )
        commit_anchor_out = self._use_latent_anchor_commit()

        if not need_decode:
            if use_pab:
                self.anchor.commit_turn(
                    turn_num=self.turn_idx + 1,
                    z_prev=self.cur_packed,
                    z_cur=out_packed,
                )
            next_packed = self.anchor.z_anchor.clone() if commit_anchor_out else out_packed
            next_grid = self.backend.unpack_latents(
                next_packed, self.latent_ids, self.h_lat, self.w_lat, dtype=self.backend.vae.dtype
            )
            self._anc_pil = None
            self._anc_q = None
            self.cur_grid = next_grid
            self.cur_packed = next_packed
            self.turn_idx += 1
            return None

        cand_tensor = self.backend.decode_packed(out_packed, self.latent_ids, self.h_lat, self.w_lat)
        # Bit-exact 8-bit quantization directly on GPU avoids CPU PIL->numpy->GPU bounce
        cand_q = quantize_tensor_u8(cand_tensor)
        need_cand_pil = decode_output or external_edit_mask is not None or self.anchor._prev_lab_tensor is None
        cand_pil: Optional[Image.Image] = tensor_to_pil(cand_q) if need_cand_pil else None

        if self.cfg.passing == "pixel":
            next_grid, next_packed = self.backend.encode_image_packed(cand_q.to(self.backend.vae.dtype))
            if use_pab:
                self.anchor.commit_turn(
                    turn_num=self.turn_idx + 1,
                    z_prev=self.cur_packed,
                    z_cur=next_packed,
                    prev_pil=self.cur_pil,
                    cur_pil=cand_pil,
                    external_edit_mask=external_edit_mask,
                    cur_tensor=cand_q,
                )
            out_pil = cand_pil
        else:
            is_reset = False
            if use_pab:
                is_reset = self.anchor.commit_turn(
                    turn_num=self.turn_idx + 1,
                    z_prev=self.cur_packed,
                    z_cur=out_packed,
                    prev_pil=self.cur_pil,
                    cur_pil=cand_pil,
                    external_edit_mask=external_edit_mask,
                    cur_tensor=cand_q,
                )
            if commit_anchor_out:
                next_packed = self.anchor.z_anchor.clone()
                if is_reset:
                    out_pil = cand_pil
                    self._anc_pil = cand_pil
                    self._anc_q = cand_q if cand_pil is not None else None
                elif self.anchor.last_edit_frac <= 0.0:
                    # Keep / zero-edit turn in closed latent passing: emit exact cached anchor frame
                    if self._anc_pil is None and decode_output:
                        anc_q = quantize_tensor_u8(
                            self.backend.decode_packed(next_packed, self.latent_ids, self.h_lat, self.w_lat)
                        )
                        self._anc_pil = tensor_to_pil(anc_q)
                        self._anc_q = anc_q
                        self.anchor.sync_reference_frame(cur_pil=self._anc_pil, cur_tensor=anc_q)
                    elif self._anc_q is not None:
                        # The emitted frame is the cached anchor, not the (discarded) candidate the
                        # commit just cached as the previous-turn Lab reference.
                        self.anchor.sync_reference_frame(cur_pil=self._anc_pil, cur_tensor=self._anc_q, sync_anchor=False)
                    out_pil = self._anc_pil
                else:
                    anc_q = quantize_tensor_u8(
                        self.backend.decode_packed(next_packed, self.latent_ids, self.h_lat, self.w_lat)
                    )
                    out_pil = tensor_to_pil(anc_q) if decode_output else None
                    self._anc_pil = out_pil
                    self._anc_q = anc_q if out_pil is not None else None
                    self.anchor.sync_reference_frame(cur_pil=out_pil, cur_tensor=anc_q)
            else:
                next_packed = out_packed
                out_pil = cand_pil
            next_grid = self.backend.unpack_latents(
                next_packed, self.latent_ids, self.h_lat, self.w_lat, dtype=self.backend.vae.dtype
            )

        self.cur_grid = next_grid
        self.cur_packed = next_packed
        if out_pil is not None:
            self.cur_pil = out_pil
        self.turn_idx += 1

        if not decode_output:
            return None
        assert out_pil is not None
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
