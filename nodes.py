# JoyImageEdit user-facing nodes
# Source: PR #14428, adapted for custom node use
#
# Supports both T2I (text-to-image) and image-editing modes:
#   - T2I mode:        connect clip + prompt only (image/vae optional)
#   - Editing mode:    connect clip + prompt + vae + image
#
# FIXES vs PR:
#   1. [BATCH] batch_size=1 validation (was: silent mismatch)
#   2. [T2I]   image and vae are optional; omitting them activates T2I mode

import math

import node_helpers
import comfy.utils
import torch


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
    """Encode a text prompt (+ optionally an image) into JoyImageEdit conditioning.

    Modes:
      - **T2I (text-to-image)**: connect only ``clip`` + ``prompt``.
        Leave ``vae`` and ``image`` disconnected.
      - **Editing**: connect ``clip`` + ``prompt`` + ``vae`` + ``image``.
        The image is resized to the nearest bucket, VAE-encoded for
        reference latents, and combined with the Qwen3-VL encoding.

    Output conditioning carries cross-attention features and,
    in editing mode, ``reference_latents`` required by the JoyImageEdit DiT.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            },
            "optional": {
                "vae": ("VAE",),
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "IMAGE")
    RETURN_NAMES = ("conditioning", "image")
    FUNCTION = "execute"
    CATEGORY = "advanced/conditioning"
    DESCRIPTION = (
        "Encodes prompt (+ optional image) into JoyImageEdit conditioning. "
        "Omit image+vae for text-to-image; connect both for image editing. "
        "Editing mode requires batch_size=1."
    )

    def execute(self, clip, prompt, vae=None, image=None):
        # ---- T2I mode: no image, text-only encoding ----
        if image is None:
            tokens = clip.tokenize(prompt, images=[])
            conditioning = clip.encode_from_tokens_scheduled(tokens)
            # Output a minimal placeholder image for downstream compatibility
            placeholder = torch.zeros(1, 64, 64, 3, device="cpu")
            return (conditioning, placeholder)

        # ---- Editing mode: image + text encoding ----
        if image.shape[0] != 1:
            raise ValueError(
                f"TextEncodeJoyImageEdit editing mode only supports batch_size=1, "
                f"got batch_size={image.shape[0]}. Process images one at a time."
            )
        if vae is None:
            raise ValueError(
                "TextEncodeJoyImageEdit editing mode requires both vae and image. "
                "Connect a VAELoader and LoadImage, or disconnect both for T2I mode."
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


class TextEncodeJoyImageEditPlus:
    """Multi-image JoyImageEdit Plus conditioning node.

    Modes:
      - **T2I**: connect only ``clip`` + ``prompt``. Leave all image inputs disconnected.
      - **Single-image edit**: connect ``image1`` (backward-compatible with Edit).
      - **Multi-image edit**: connect ``image1`` through ``image4`` as needed.
        Each connected image is VAE-encoded into a reference latent and fed to
        the Qwen3-VL text encoder.

    All reference images are resized to a common 1024-base bucket determined
    by the first image. The output conditioning carries ``reference_latents``
    when at least one image is provided.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            },
            "optional": {
                "vae": ("VAE",),
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "image3": ("IMAGE",),
                "image4": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "IMAGE")
    RETURN_NAMES = ("conditioning", "image")
    FUNCTION = "execute"
    CATEGORY = "advanced/conditioning"
    DESCRIPTION = (
        "Multi-image JoyImageEdit Plus encoding. Connect 1-4 reference images; "
        "all are VAE-encoded as reference latents. Omit all images for T2I. "
        "Images may have different native sizes — they are resized to a common bucket."
    )

    def execute(self, clip, prompt, vae=None,
                image1=None, image2=None, image3=None, image4=None):
        # Collect connected images
        images = [img for img in [image1, image2, image3, image4] if img is not None]
        num_images = len(images)

        # ---- T2I mode ----
        if num_images == 0:
            tokens = clip.tokenize(prompt, images=[])
            conditioning = clip.encode_from_tokens_scheduled(tokens)
            placeholder = torch.zeros(1, 64, 64, 3, device="cpu")
            return (conditioning, placeholder)

        # ---- Editing mode (1-4 reference images) ----
        if vae is None:
            raise ValueError(
                "TextEncodeJoyImageEditPlus: vae is required for image editing. "
                "Connect a VAELoader, or disconnect all images for T2I mode."
            )
        for i, img in enumerate(images, 1):
            if img.shape[0] != 1:
                raise ValueError(
                    f"TextEncodeJoyImageEditPlus: image{i} batch_size must be 1, "
                    f"got {img.shape[0]}."
                )

        # Determine common bucket from first image
        ref0 = images[0].movedim(-1, 1)
        bucket_h, bucket_w = _find_best_bucket(ref0.shape[2], ref0.shape[3])

        # Resize all images to the common bucket for VAE encoding and VL input
        ref_latents = []
        images_vl = []

        for i, img in enumerate(images):
            samples = img.movedim(-1, 1)

            # VAE resolution: common bucket
            s_vae = comfy.utils.common_upscale(
                samples, bucket_w, bucket_h, "bilinear", "center"
            )
            # VL resolution: ~384px area for the Qwen3-VL encoder
            total_pixels = 384 * 384
            vl_scale = math.sqrt(total_pixels / (samples.shape[3] * samples.shape[2]))
            vl_w = round(samples.shape[3] * vl_scale)
            vl_h = round(samples.shape[2] * vl_scale)
            s_vl = comfy.utils.common_upscale(
                samples, vl_w, vl_h, "area", "disabled"
            )

            ref_latents.append(vae.encode(s_vae.movedim(1, -1)[:, :, :, :3]))
            images_vl.append(s_vl.movedim(1, -1))

        # Build multi-image prompt template
        image_prompt_parts = []
        for i in range(num_images):
            image_prompt_parts.append(
                f"Picture {i + 1}: <|vision_start|><|image_pad|><|vision_end|>"
            )
        image_prompt = "\n".join(image_prompt_parts) + "\n"

        full_text = image_prompt + prompt

        # Use the JoyImage system template for multi-image
        llama_template = (
            "<|im_start|>system\n \\nDescribe the image by detailing the color, shape, size, texture, "
            "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        )

        tokens = clip.tokenize(
            full_text, images=images_vl, llama_template=llama_template
        )
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        conditioning = node_helpers.conditioning_set_values(
            conditioning,
            {"reference_latents": ref_latents},
            append=True,
        )

        # Return the first image resized to bucket for downstream VAE encode
        resized_out = comfy.utils.common_upscale(
            images[0].movedim(-1, 1), bucket_w, bucket_h, "bilinear", "center"
        ).movedim(1, -1)[:, :, :, :3]

        return (conditioning, resized_out)


# Traditional custom node registration
NODE_CLASS_MAPPINGS = {
    "TextEncodeJoyImageEdit": TextEncodeJoyImageEdit,
    "TextEncodeJoyImageEditPlus": TextEncodeJoyImageEditPlus,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TextEncodeJoyImageEdit": "Text Encode (JoyImageEdit)",
    "TextEncodeJoyImageEditPlus": "Text Encode (JoyImageEdit Plus)",
}
