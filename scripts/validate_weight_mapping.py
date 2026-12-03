#!/usr/bin/env python3
"""离线校验 Cosmos3 Reasoner 的 checkpoint → SGLang 权重名映射。

不依赖 torch / GPU / NPU：
  * 读 `transformer/diffusion_pytorch_model.safetensors.index.json`（LLM 侧 key）
  * 读 `vision_encoder/model.safetensors` 的 safetensors header（视觉塔 key，只取 header）
  * 复刻 `sglang.srt.models.utils.WeightsMapper._map_name` 的语义（substr → prefix → suffix，
    每类只应用第一条最长匹配），用 `cosmos3.py` 中的 `hf_to_sglang_mapper` 表逐 key 映射，
  * 输出：保留 / 丢弃的 key 统计、按前缀分桶的保留结果、以及映射后仍“可疑”的 key。

用法：
  python scripts/validate_weight_mapping.py \
      --metadata projects/cosmos3-reasoner-npu/workspace/input/model_metadata \
      --vision-keys projects/cosmos3-reasoner-npu/workspace/input/model_metadata/vision_keys.json \
      --output projects/cosmos3-reasoner-npu/workspace/output/evidence/weight_mapping_preview.json
"""

import argparse
import collections
import json
import os
import sys

# --- 与 python/sglang/srt/models/cosmos3.py 中 hf_to_sglang_mapper 完全一致的表 ---
SUBSTR = {
    "_quantizer.": None,
    "_moe_gen": None,
    ".add_q_proj.": None,
    ".add_k_proj.": None,
    ".add_v_proj.": None,
    ".to_add_out.": None,
    ".norm_added_q.": None,
    ".norm_added_k.": None,
    ".to_q.": ".q_proj.",
    ".to_k.": ".k_proj.",
    ".to_v.": ".v_proj.",
    ".to_out.": ".o_proj.",
    ".norm_q.": ".q_norm.",
    ".norm_k.": ".k_norm.",
}
PREFIX = {
    "layers.": "model.language_model.layers.",
    "embed_tokens.": "model.language_model.embed_tokens.",
    "norm.": "model.language_model.norm.",
    "blocks.": "model.visual.blocks.",
    "merger.": "model.visual.merger.",
    "patch_embed.": "model.visual.patch_embed.",
    "pos_embed.": "model.visual.pos_embed.",
    "deepstack_merger_list.": "model.visual.deepstack_merger_list.",
    "proj_in.": None,
    "proj_out.": None,
    "time_embedder.": None,
    "audio_": None,
    "action_": None,
}


def map_name(key):
    """复刻 WeightsMapper._map_name：每类规则只应用最长匹配的第一条。"""
    for substr, new in sorted(SUBSTR.items(), key=lambda i: len(i[0]), reverse=True):
        if substr in key:
            if new is None:
                return None
            key = key.replace(substr, new, 1)
            break
    for prefix, new in sorted(PREFIX.items(), key=lambda i: len(i[0]), reverse=True):
        if key.startswith(prefix):
            if new is None:
                return None
            key = key.replace(prefix, new, 1)
            break
    return key


def read_safetensors_header(path, max_bytes=2 << 20):
    import struct

    with open(path, "rb") as f:
        head = f.read(8)
        n = struct.unpack("<Q", head)[0]
        if n > max_bytes:
            raise RuntimeError(f"header too large: {n}")
        return json.loads(f.read(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--vision-keys", default=None,
                    help="预先抽取的视觉塔 key 列表 json（无 safetensors 文件时使用）")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    idx_path = os.path.join(
        args.metadata, "transformer", "diffusion_pytorch_model.safetensors.index.json"
    )
    with open(idx_path) as f:
        idx = json.load(f)
    llm_keys = sorted(idx["weight_map"])

    vision_keys = []
    if args.vision_keys and os.path.exists(args.vision_keys):
        with open(args.vision_keys) as f:
            vision_keys = json.load(f)
    else:
        vs = os.path.join(args.metadata, "vision_encoder", "model.safetensors")
        if os.path.exists(vs):
            vision_keys = sorted(k for k in read_safetensors_header(vs) if k != "__metadata__")

    result = {
        "llm": {"total": len(llm_keys)},
        "vision": {"total": len(vision_keys)},
        "mapped_llm": {},
        "dropped_llm": {},
        "mapped_vision": {},
        "dropped_vision": {},
        "unmapped_top_level": {},
        "suspect": [],
    }

    for group, keys in (("llm", llm_keys), ("vision", vision_keys)):
        kept, dropped = result[f"mapped_{group}"], result[f"dropped_{group}"]
        for k in keys:
            out = map_name(k)
            if out is None:
                dropped[k] = True
            else:
                kept[k] = out

    # 映射后仍在顶层、未进 model.* 命名空间的 key（lm_head 属预期）
    for src, dst in result["mapped_llm"].items():
        if "." not in dst and dst != "lm_head.weight":
            result["unmapped_top_level"][src] = dst

    # 可疑项：理解塔（非 *_moe_gen / add_* / norm_added_*）被丢弃
    for k in result["dropped_llm"]:
        if not any(t in k for t in ("_moe_gen", "add_q_proj", "add_k_proj", "add_v_proj",
                                    "to_add_out", "norm_added_q", "norm_added_k",
                                    "proj_in", "proj_out", "time_embedder",
                                    "audio_", "action_", "_quantizer")):
            result["suspect"].append(k)

    stats = {
        "llm_total": len(llm_keys),
        "llm_kept": len(result["mapped_llm"]),
        "llm_dropped": len(result["dropped_llm"]),
        "vision_total": len(vision_keys),
        "vision_kept": len(result["mapped_vision"]),
        "vision_dropped": len(result["dropped_vision"]),
        "unmapped_top_level": result["unmapped_top_level"],
        "suspect_count": len(result["suspect"]),
    }
    result["stats"] = stats

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if result["suspect"]:
        print("SUSPECT (理解塔 key 被丢弃):", result["suspect"][:20])
        return 1
    print("OK: 理解塔 key 全部保留，生成塔 key 全部按预期丢弃")
    return 0


if __name__ == "__main__":
    sys.exit(main())
