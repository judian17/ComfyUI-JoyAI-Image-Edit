[English version](./README.md)

此仓库为 JoyAI-Image 系列的原生 ComfyUI 实现，来自 JoyAI 官方提交的 Pull request：  
[https://github.com/Comfy-Org/ComfyUI/pull/14428](https://github.com/Comfy-Org/ComfyUI/pull/14428)

> **环境要求：** ComfyUI **v0.25.0 及以上版本**，此版本开始原生支持 Qwen3-VL（PR #14298）。

## 支持的模型

| 模型 | 节点 | 官方仓库 |
|------|------|----------|
| JoyAI-Image-Edit（单图编辑 / T2I） | `TextEncodeJoyImageEdit` | [jdopensource/JoyAI-Image-Edit-ComfyUI](https://huggingface.co/jdopensource/JoyAI-Image-Edit-ComfyUI) |
| JoyAI-Image-Edit-Plus（多图编辑 / T2I） | `TextEncodeJoyImageEditPlus`（最多 4 张参考图） | [jdopensource/JoyAI-Image-Edit-Plus-Diffusers](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Plus-Diffusers) |

> Edit Plus 模型为 diffusers 分片格式，需先用 `convert_plus.py` 合并为单文件：
> ```bash
> cd custom_nodes/comfyui_joyimage_edit
> python convert_plus.py <下载的diffusers文件夹> <输出.safetensors>
> ```

## 量化模型

利用 Comfy-kitchen 量化的 NVFP4 模型权重：  
[https://huggingface.co/aha2023/JoyAI-Image-Edit-ComfyUI-NVfp4](https://huggingface.co/aha2023/JoyAI-Image-Edit-ComfyUI-NVfp4)

自定义节点中提供了两种量化配置：
- `config_nvfp4.json` — 平衡配置（注意力 FP8 + MLP NVFP4）
- `config_nvfp4_extreme.json` — 极致压缩（全量 NVFP4）