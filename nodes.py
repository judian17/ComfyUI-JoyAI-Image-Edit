# JoyImageEdit user-facing nodes
# Source: PR #14428, adapted for custom node use
#
# FIXES vs PR:
#   1. [BATCH] Added batch_size=1 validation to prevent silent errors with batch>1
#   2. Converted from ComfyExtension API to traditional NODE_CLASS_MAPPINGS

import node_helpers
import comfy.utils


# fmt: off
BUCKETS_1024 = [
    (512, 1792), (512, 1856), (512, 1920), (512, 1984), (512, 2048),
    (576, 1600), (576, 1664), (576, 1728), (576, 1792),
    (640, 1472), (640, 1536), (640, 1600),
    (704, 1344), (704, 1408), (704, 1472),
    (768, 1216), (768, 1280), (768, 1344),
    (832, 1152), (832, 1216),
    (896, 1088), (896, 1152),
    (960, 1024), (960, 1088),
    (1024, 960), (1024, 1024),
    (1088, 896), (1088, 960),
    (1152, 832), (1152, 896),
    (1216, 768), (1216, 832),
    (1280, 768),
    (1344, 704), (1344, 768),
    (1408, 704),
    (1472, 640), (1472, 704),
    (1536, 640),
    (1600, 576), (1600, 640),
    (1664, 576),
    (1728, 576),
    (1792, 512), (1792, 576),
    (1856, 512),
    (1920, 512),
    (1984, 512),
    (2048, 512),
]
# fmt: on


def _find_best_bucket(height: int, width: int) -> tuple:
    target_ratio = height / width
    return min(BUCKETS_1024, key=lambda hw: abs(hw[0] / hw[1] - target_ratio))


class TextEncodeJoyImageEdit:
    """Encode an image + text prompt into JoyImageEdit conditioning.

    The image is resized to the nearest supported bucket resolution,
    VAE-encoded for reference latents, and combined with the Qwen3-VL
    text encoding. Output conditioning carries both cross-attention
    features and reference_latents required by the JoyImageEdit DiT.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "vae": ("VAE",),
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "IMAGE")
    RETURN_NAMES = ("conditioning", "image")
    FUNCTION = "execute"
    CATEGORY = "advanced/conditioning"
    DESCRIPTION = (
        "Encodes an image + text prompt into JoyImageEdit conditioning. "
        "Must be connected to both positive and negative conditioning inputs. "
        "Currently supports batch_size=1 only."
    )

    def execute(self, clip, prompt, vae, image):
        # ---- FIX: validate batch size (PR issue #1) ----
        if image.shape[0] != 1:
            raise ValueError(
                f"TextEncodeJoyImageEdit currently only supports batch_size=1, "
                f"got batch_size={image.shape[0]}. Please process images one at a time."
            )

        samples = image.movedim(-1, 1)
        src_h, src_w = samples.shape[2], samples.shape[3]
        bucket_h, bucket_w = _find_best_bucket(src_h, src_w)

        resized = comfy.utils.common_upscale(
            samples, bucket_w, bucket_h, "bilinear", "center"
        )
        resized_image = resized.movedim(1, -1)[:, :, :, :3]

        tokens = clip.tokenize(prompt, images=[resized_image])
        conditioning = clip.encode_from_tokens_scheduled(tokens)

        ref_latent = vae.encode(resized_image)
        conditioning = node_helpers.conditioning_set_values(
            conditioning,
            {"reference_latents": [ref_latent]},
            append=True,
        )

        return (conditioning, resized_image)


# Traditional custom node registration
NODE_CLASS_MAPPINGS = {
    "TextEncodeJoyImageEdit": TextEncodeJoyImageEdit,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TextEncodeJoyImageEdit": "Text Encode (JoyImageEdit)",
}
