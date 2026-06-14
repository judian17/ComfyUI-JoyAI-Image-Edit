# JoyImageEdit supported model configuration
# Source: PR #14428, adapted for custom node use

import torch

from comfy import supported_models_base
from comfy import latent_formats
from comfy.text_encoders.hunyuan_video import llama_detect

from .joyimage_model_base import JoyImageModelBase


class JoyImageModel(supported_models_base.BASE):
    """JoyImageEdit model config — registered into comfy.supported_models.models."""

    unet_config = {
        "image_model": "joyimage",
    }

    # multiplier=1000: transformer's time embedding trained on t in [0,1000]
    sampling_settings = {
        "multiplier": 1000,
        "shift": 1.5,
    }

    memory_usage_factor = 1.8

    unet_extra_config = {
        "theta": 10000,
        "rope_dim_list": [16, 56, 56],
    }

    # AutoencoderKLWan: z_dim=16, scale_factor_spatial=8, scale_factor_temporal=4
    latent_format = latent_formats.Wan21

    supported_inference_dtypes = [torch.bfloat16, torch.float32]

    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    def get_model(self, state_dict, prefix="", device=None):
        return JoyImageModelBase(self, device=device)

    def clip_target(self, state_dict={}):
        """Lazy-imported so this module stays importable without TE deps."""
        from . import joyimage_te

        pref = self.text_encoder_key_prefix[0]
        qwen3vl_detect = llama_detect(
            state_dict, "{}qwen3vl.transformer.".format(pref)
        )
        return supported_models_base.ClipTarget(
            joyimage_te.JoyImageTokenizer,
            joyimage_te.te(**qwen3vl_detect),
        )
