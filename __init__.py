# comfyui-joyimage-edit
# Custom node adding JoyImageEdit native model support to ComfyUI
# without modifying ComfyUI source code.
#
# Adapted from PR #14428 (feice-huang/joyimage-edit-pr) with fixes:
#   1. [BATCH]  batch_size=1 validation in node (was: silent mismatch)
#   2. [MEMORY] direct dim=2 concat instead of 6D stack+rotate (was: wasteful alloc)
#   3. [RMNORM] accept both .weight and .scale for RMSNorm params (was: KeyError)
#   4. [TE DET] auto-detect JoyImage TE in load_text_encoder_state_dicts only;
#      no generic Qwen3-VL enum extension needed (was: break Ideogram4)
#
# Monkey-patch injection points:
#   - model_detection.detect_unet_config  → JoyImage model auto-detection
#   - supported_models.models             → JoyImage model class registration
#   - sd.load_text_encoder_state_dicts    → JoyImage TE auto-detection + loading

import logging
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

_logger = logging.getLogger(__name__)
_patches_applied = False


# ===========================================================================
# Monkey-patches (applied once on first import)
# ===========================================================================

def _apply_patches():
    global _patches_applied
    if _patches_applied:
        return
    _patches_applied = True

    for name, fn in [
        ("model_detection", _patch_model_detection),
        ("supported_models", _patch_supported_models),
        ("sd load_text_encoder_state_dicts", _patch_sd_load_te),
        ("CLIPLoader type list", _patch_clip_loader),
    ]:
        try:
            fn()
        except Exception as e:
            _logger.warning(
                "comfyui-joyimage-edit: failed to patch %s: %s", name, e
            )
        else:
            _logger.debug("comfyui-joyimage-edit: patched %s.", name)

    _logger.info(
        "comfyui-joyimage-edit: monkey-patch sequence complete."
    )


def _count_blocks(state_dict_keys, prefix_template):
    """Count blocks by checking if any key starts with the formatted prefix."""
    count = 0
    while True:
        prefix = prefix_template.format(count)
        if any(k.startswith(prefix) for k in state_dict_keys):
            count += 1
        else:
            break
    return count


# ---- 1. Model detection ---------------------------------------------------

def _patch_model_detection():
    """Inject JoyImageEdit auto-detection into detect_unet_config.

    FIX (PR issue #3): accept both `.weight` and `.scale` for RMSNorm params.
    """
    import comfy.model_detection

    original = comfy.model_detection.detect_unet_config

    def patched_detect_unet_config(state_dict, key_prefix, metadata=None):
        state_dict_keys = set(state_dict.keys())
        key = lambda k: "{}{}".format(key_prefix, k)

        # JoyImageEdit detection (runs before original function)
        if (
            key("double_blocks.0.attn.img_attn_qkv.weight") in state_dict_keys
            and key("condition_embedder.time_embedder.linear_1.weight") in state_dict_keys
            and key("img_in.weight") in state_dict_keys
            and getattr(state_dict[key("img_in.weight")], "shape", None) is not None
            and len(state_dict[key("img_in.weight")].shape) == 5
        ):
            img_in = state_dict[key("img_in.weight")]
            dit_config = {}
            dit_config["image_model"] = "joyimage"
            dit_config["in_channels"] = img_in.shape[1]
            dit_config["hidden_size"] = img_in.shape[0]
            dit_config["patch_size"] = list(img_in.shape[2:])
            dit_config["num_layers"] = _count_blocks(
                state_dict_keys, key("double_blocks.") + "{}."
            )

            # FIX: accept both .weight and .scale for RMSNorm (PR issue #3)
            head_dim_key = key("double_blocks.0.attn.img_attn_q_norm.weight")
            if head_dim_key not in state_dict:
                head_dim_key = key("double_blocks.0.attn.img_attn_q_norm.scale")
            head_dim = state_dict[head_dim_key].shape[0]
            dit_config["num_attention_heads"] = dit_config["hidden_size"] // head_dim

            dit_config["text_dim"] = state_dict[
                key("condition_embedder.text_embedder.linear_1.weight")
            ].shape[1]
            return dit_config

        # Fall through to original detection
        return original(state_dict, key_prefix, metadata)

    comfy.model_detection.detect_unet_config = patched_detect_unet_config


# ---- 2. Model registration ------------------------------------------------

def _patch_supported_models():
    """Register JoyImageModel into the supported models list."""
    import comfy.supported_models
    from .joyimage_supported import JoyImageModel

    already = any(
        getattr(m, "unet_config", {}).get("image_model") == "joyimage"
        for m in comfy.supported_models.models
    )
    if not already:
        comfy.supported_models.models.append(JoyImageModel)


# ---- 3. Text encoder loading ----------------------------------------------

def _patch_sd_load_te():
    """Intercept load_text_encoder_state_dicts for JoyImage TE auto-detection.

    FIX (PR issue #4): Auto-detect JoyImage TE by its unique
    model.language_model.* + model.visual.* key pair. This check is
    specific to the JoyImage Qwen3-VL checkpoint format and does NOT
    match standard Qwen3 checkpoints (model.layers.*), so Ideogram4
    and other Qwen3-VL users are unaffected.
    """
    import comfy.sd
    from comfy.text_encoders.hunyuan_video import llama_detect
    from . import joyimage_te

    _original_load_te = comfy.sd.load_text_encoder_state_dicts

    def patched_load_text_encoder_state_dicts(
        state_dicts=None, embedding_directory=None,
        clip_type=None, model_options=None, disable_dynamic=False,
    ):
        if state_dicts is None:
            state_dicts = []
        if model_options is None:
            model_options = {}
        if clip_type is None:
            clip_type = comfy.sd.CLIPType.STABLE_DIFFUSION

        # Auto-detect JoyImage text encoder — works regardless of CLIPLoader type
        if len(state_dicts) == 1:
            sd = state_dicts[0]
            has_llm = "model.language_model.layers.0.self_attn.q_norm.weight" in sd
            has_vis = "model.visual.patch_embed.proj.weight" in sd
            if has_llm and has_vis:
                _logger.info(
                    "comfyui-joyimage-edit: auto-detected JoyImage Qwen3-VL "
                    "text encoder, loading with JoyImageTokenizer."
                )

                class EmptyClass:
                    pass

                clip_target = EmptyClass()
                clip_target.params = {}

                joyimage_detect = llama_detect(sd, "model.language_model.")
                clip_target.clip = joyimage_te.te(**joyimage_detect)
                clip_target.tokenizer = joyimage_te.JoyImageTokenizer

                # Build a proper CLIP object (matching the original function's
                # return path at sd.py line 1715).  The CLIP constructor
                # instantiates the model, wraps it in a ModelPatcher, and
                # exposes the `.patcher` that load_clip expects.
                parameters = comfy.utils.calculate_parameters(sd)
                tokenizer_data = {}
                clip = comfy.sd.CLIP(
                    clip_target,
                    embedding_directory=embedding_directory,
                    parameters=parameters,
                    tokenizer_data=tokenizer_data,
                    state_dict=state_dicts,
                    model_options=model_options,
                    disable_dynamic=disable_dynamic,
                )
                return clip

        # Not JoyImage — pass through to original handler
        return _original_load_te(
            state_dicts=state_dicts,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    comfy.sd.load_text_encoder_state_dicts = patched_load_text_encoder_state_dicts


# ---- 4. CLIPLoader type dropdown ------------------------------------------

def _patch_clip_loader():
    """Add "joyimage" to the CLIPLoader type dropdown for convenience.

    Since our load_text_encoder_state_dicts patch auto-detects the
    JoyImage Qwen3-VL TE by its state-dict keys, selecting "joyimage"
    or any other type works identically — the dropdown entry is purely
    cosmetic to help users know JoyImage is supported.
    """
    import nodes

    _original_input_types = nodes.CLIPLoader.INPUT_TYPES

    @classmethod
    def patched_input_types(cls):
        result = _original_input_types.__func__(cls)
        types = list(result["required"]["type"][0])
        if "joyimage" not in types:
            types.append("joyimage")
            result["required"]["type"] = (types,)
        return result

    nodes.CLIPLoader.INPUT_TYPES = patched_input_types


# ===========================================================================
# Apply patches on import
# ===========================================================================

_apply_patches()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
