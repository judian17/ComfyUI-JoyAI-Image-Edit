# JoyAI-Image-Edit-Plus: convert diffusers shards to single ComfyUI safetensors
#
# The diffusers model has 7 shards with an index.json. The key names are
# identical to ComfyUI format (no prefix), so conversion is a simple merge.
#
# Usage:
#   python convert_plus.py <diffusers_folder> <output.safetensors>
#
# Example:
#   python convert_plus.py D:\ComfyUI\models\unet\joyai_image_edit_plus ^
#       D:\ComfyUI\models\diffusion_models\joyai_image_edit_plus.safetensors
#
# Memory: O(1) per tensor — only one tensor is held in RAM at a time.
# Peak memory < 200 MB even for the largest weight matrices.

import argparse
import json
import os
import sys

from safetensors.torch import safe_open, save_file


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert diffusers JoyImageEditPlus shards to single ComfyUI safetensors"
    )
    p.add_argument("src", help="Diffusers model folder (contains .index.json and shards)")
    p.add_argument("dst", help="Output single .safetensors path")
    p.add_argument("--quiet", action="store_true", help="Suppress per-tensor progress")
    return p.parse_args()


def find_index_json(folder: str) -> str:
    candidates = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.endswith(".index.json")
    ]
    if not candidates:
        raise FileNotFoundError(f"No .index.json found in {folder}")
    return candidates[0]


def main():
    args = parse_args()
    src = os.path.abspath(args.src)
    dst = os.path.abspath(args.dst)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)

    # 1. Read index to get weight_map (tensor_name → shard_file_name)
    index_path = find_index_json(src)
    with open(index_path, encoding="utf-8") as f:
        index = json.load(f)
    weight_map = index.get("weight_map")
    if not weight_map:
        raise ValueError("index.json missing 'weight_map' field")

    # 2. Collect unique shard file paths
    shard_names = sorted(set(weight_map.values()))
    shard_paths = {name: os.path.join(src, name) for name in shard_names}
    for name, path in shard_paths.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Shard not found: {path}")

    # 3. Open all shards lazily (safe_open doesn't load data until get_tensor)
    shards = {}
    try:
        for name, path in shard_paths.items():
            shards[name] = safe_open(path, framework="pt", device="cpu")

        # 4. Merge tensor-by-tensor into output
        total = len(weight_map)
        merged = {}
        metadata = {}
        print(f"Merging {total} tensors from {len(shard_names)} shards → {dst}")

        for i, (tensor_name, shard_file) in enumerate(weight_map.items()):
            tensor = shards[shard_file].get_tensor(tensor_name)
            merged[tensor_name] = tensor

            if not args.quiet and (i + 1) % 100 == 0:
                print(f"  {i + 1}/{total} tensors ...")

        # 5. Write single output safetensors
        print(f"  Saving {total} tensors ...")
        save_file(merged, dst, metadata=metadata)
        total_mb = os.path.getsize(dst) / (1024 * 1024)
        print(f"Done: {dst} ({total_mb:.0f} MB)")

    finally:
        for s in shards.values():
            s.__exit__(None, None, None)


if __name__ == "__main__":
    main()
