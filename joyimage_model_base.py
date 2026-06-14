# JoyImageEdit BaseModel subclass
# Source: PR #14428, adapted for custom node use
#
# KEY FIXES vs PR:
#   1. [MEMORY] Replace 6D stack+rotate+reshape with direct dim=2 concat — saves
#      2 full-volume intermediate allocations per denoising step.
#   2. [MONKEY-PATCH] JoyImageTransformer3DModel imported from our local module
#      instead of comfy.ldm.joyimage.model.

import math

import torch

from comfy import model_base
from comfy import model_management
from comfy import conds
from comfy.model_base import BaseModel, ModelType

from .joyimage_model import JoyImageTransformer3DModel


def _convert_tensor(tensor, dtype, device):
    """Move and cast a tensor to the target dtype/device."""
    if tensor is None:
        return None
    if hasattr(tensor, "to"):
        return tensor.to(device=device, dtype=dtype)
    return tensor


class JoyImageModelBase(BaseModel):
    """JoyImageEdit model: 6D ref-latent handling + hard-wired guidance rescale.

    The 6D→5D stacking is done here (not in the transformer) so the
    transformer remains 5D-in/5D-out. FIXED to use direct concat instead
    of the stack+rotate intermediate to save VRAM in the hot path.
    """

    def __init__(self, model_config, model_type=ModelType.FLOW, device=None):
        super().__init__(
            model_config, model_type, device=device,
            unet_model=JoyImageTransformer3DModel,
        )
        self.memory_usage_factor_conds = ("ref_latents",)

    # ---- Guidance rescale --------------------------------------------------

    @staticmethod
    def _guidance_rescale_cfg(args):
        """CFG combine + per-row L2 rescale in eps-space (guidance rescale)."""
        cond = args["cond"]
        uncond = args["uncond"]
        cond_scale = args["cond_scale"]
        comb = uncond + cond_scale * (cond - uncond)
        cond_norm = torch.norm(cond, dim=1, keepdim=True)
        comb_norm = torch.norm(comb, dim=1, keepdim=True)
        return comb * (cond_norm / comb_norm.clamp_min(1e-6))

    def _ensure_guidance_rescale_installed(self):
        """Self-install the hard-wired guidance rescale function.

        Idempotent; raises RuntimeError if a different sampler_cfg_function
        is already installed (e.g., a CFGNorm node), since that would
        silently override JoyImage's required rescale.
        """
        patcher = self.current_patcher
        if patcher is None:
            return
        existing = patcher.model_options.get("sampler_cfg_function", None)
        if existing is JoyImageModelBase._guidance_rescale_cfg:
            return
        if existing is not None:
            raise RuntimeError(
                "JoyImage requires its built-in CFG guidance-rescale function "
                "(comb * cond_norm / comb_norm); an external sampler_cfg_function "
                "(e.g. CFGNorm) is already installed and would override it. "
                "Remove the external function before sampling JoyImage."
            )
        patcher.set_model_sampler_cfg_function(
            JoyImageModelBase._guidance_rescale_cfg
        )

    # ---- Conditioning ------------------------------------------------------

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        cross_attn = kwargs.get("cross_attn", None)
        if cross_attn is not None:
            out["c_crossattn"] = conds.CONDRegular(cross_attn)
        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents is None or len(ref_latents) == 0:
            raise ValueError(
                "JoyImageEdit is an edit model: every conditioning (positive AND "
                "negative) must carry reference_latents. Connect the same image+vae "
                "into both TextEncodeJoyImageEdit nodes. Empty negative prompts still "
                "need image+vae wired."
            )
        latents = []
        for lat in ref_latents:
            latents.append(self.process_latent_in(lat))
        out["ref_latents"] = conds.CONDList(latents)
        return out

    def extra_conds_shapes(self, **kwargs):
        out = {}
        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents is not None:
            out["ref_latents"] = list([
                1, 16,
                sum(map(lambda a: math.prod(a.size()), ref_latents)) // 16,
            ])
        return out

    # ---- Forward (FIXED: direct concat, no 6D stack+rotate) ----------------

    def _apply_model(
        self, x, t, c_concat=None, c_crossattn=None, control=None,
        transformer_options={}, **kwargs,
    ):
        if c_concat is not None:
            raise ValueError(
                "JoyImage does not support c_concat / noise_concat conditioning"
            )
        if control is not None:
            raise ValueError(
                "JoyImageEdit: control (ControlNet) is not supported."
            )

        self._ensure_guidance_rescale_installed()

        sigma = t
        xc = self.model_sampling.calculate_input(sigma, x)
        context = c_crossattn
        dtype = self.get_dtype_inference()
        xc = xc.to(dtype)
        device = xc.device
        t_in = self.model_sampling.timestep(t).float()
        if context is not None:
            context = model_management.cast_to_device(context, device, dtype)

        # Collect and convert extra conditioning tensors
        extra_conds = {}
        for o in kwargs:
            extra = kwargs[o]
            if hasattr(extra, "dtype"):
                extra = _convert_tensor(extra, dtype, device)
            elif isinstance(extra, list):
                extra = [_convert_tensor(e, dtype, device) for e in extra]
            extra_conds[o] = extra

        ref_latents = extra_conds.pop("ref_latents", None)
        if ref_latents is None or len(ref_latents) == 0:
            raise ValueError(
                "JoyImageEdit forward requires ref_latents; got none."
            )

        # ---- FIXED: direct concat on dim=2 instead of 6D stack+rotate+reshape ----
        # PR original (wasteful):
        #   stacked = torch.stack([*ref_5d, xc], dim=1)          # (B,n,C,T,H,W)
        #   rotated = torch.cat([stacked[:,-1:], stacked[:,:-1]], dim=1)
        #   flat = rotated.permute(0,2,1,3,4,5).reshape(B,C,n*T,H,W)
        #
        # FIXED: concat [xc, *ref_5d] on temporal axis dim=2, zero extra allocs.
        b, c, t_noise, h, w = xc.shape
        ref_5d = []
        for r in ref_latents:
            if r.shape[-3:] != xc.shape[-3:]:
                raise ValueError(
                    "JoyImageEdit: reference latent spatial/temporal shape "
                    "{} must match noise {}.".format(
                        tuple(r.shape), tuple(xc.shape)
                    )
                )
            ref_5d.append(r.to(device=device, dtype=dtype))

        # noise goes first in the temporal sequence
        parts = [xc] + ref_5d
        flat = torch.cat(parts, dim=2)  # (B, C, n_total*T, H, W)
        n_ref = len(ref_5d)

        if extra_conds:
            raise ValueError(
                "JoyImageEdit: unexpected extra_conds keys {} reached "
                "the transformer.".format(list(extra_conds.keys()))
            )

        model_output = self.diffusion_model(flat, t_in, context)

        # Extract noise prediction from slot 0 (the first t_noise channels on dim=2)
        noise_pred = model_output[:, :, :t_noise]  # (B, C, T, H, W)

        return self.model_sampling.calculate_denoised(sigma, noise_pred.float(), x)
