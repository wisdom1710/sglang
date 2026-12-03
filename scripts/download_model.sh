#!/usr/bin/env bash
# 下载 nvidia/Cosmos3-Nano 的 **Reasoner 所需子集**（不含生成塔用到的 vae / sound_tokenizer）。
#
# 为什么不能只下理解塔：统一 checkpoint 把理解塔 LLM 与生成塔权重放在同一批
# transformer/*.safetensors 分片里（7 个分片共 30.35GB），无法按文件裁剪；
# 生成塔 key 由 `Cosmos3ForConditionalGeneration.hf_to_sglang_mapper` 在加载时丢弃。
#
# 用法：
#   bash scripts/download_model.sh /path/to/Cosmos3-Nano
#   HF_ENDPOINT=https://hf-mirror.com bash scripts/download_model.sh /path/to/Cosmos3-Nano
#
# 依赖：huggingface_hub >= 0.23（`hf` CLI 或 python -m huggingface_hub）
set -euo pipefail

DEST="${1:?用法: $0 <本地目录>}"
REVISION="45666784803b3a7ad577e0def405f9afcc3bddb2"
MODEL="nvidia/Cosmos3-Nano"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

INCLUDES=(
  "config.json"
  "generation_config.json"
  "model_index.json"
  "preprocessor_config.json"
  "video_preprocessor_config.json"
  "tokenizer.json"
  "tokenizer_config.json"
  "vocab.json"
  "merges.txt"
  "chat_template.json"
  "text_tokenizer/*"
  "transformer/config.json"
  "transformer/diffusion_pytorch_model.safetensors.index.json"
  "transformer/diffusion_pytorch_model-*.safetensors"
  "vision_encoder/config.json"
  "vision_encoder/model.safetensors"
  "assets/example_reasoning_prompt.json"
  "assets/example_reasoning_input.png"
)

ARGS=()
for p in "${INCLUDES[@]}"; do ARGS+=(--include "$p"); done

echo "[download] model=${MODEL} revision=${REVISION} endpoint=${HF_ENDPOINT}"
echo "[download] dest=${DEST}"
mkdir -p "${DEST}"

hf download "${MODEL}" \
  --revision "${REVISION}" \
  --local-dir "${DEST}" \
  "${ARGS[@]}"

echo "[download] 完成，占用："
du -sh "${DEST}"
du -sh "${DEST}/transformer" "${DEST}/vision_encoder"
