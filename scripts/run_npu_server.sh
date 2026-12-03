#!/usr/bin/env bash
# 在 Ascend NPU 上启动 Cosmos3 Nano Reasoner 的 SGLang OpenAI 兼容服务。
#
# 用法：
#   bash scripts/run_npu_server.sh /path/to/Cosmos3-Nano [额外 sglang 参数...]
#
# 环境变量：PORT（默认 8000）、TP（默认 1）、MEM_FRACTION（默认 0.80）
#
# 说明：
#   * Cosmos3 统一 checkpoint 的 diffusers 布局由 `Cosmos3ForConditionalGeneration`
#     的 allow_patterns_overrides / secondary_weights 处理，无需手工搬权重；
#   * 生成塔（diffusion / sound / action）权重在加载时被 hf_to_sglang_mapper 丢弃；
#   * NPU 侧 attention backend 必须显式指定 `ascend`。
#
# 环境要求（A3/910 实测，2026-12-03）：
#   * torch >= 2.10：sglang 主干的 kernel 入口 import
#     `torch.fx.experimental.symbolic_shapes.guard_or_false`，2.7.1 没有该符号；
#   * torch_npu 与 torch 版本严格配对（实测 torch 2.10.0 + torch_npu 2.10.0.post7 + CANN 9.1.0）；
#   * 必须 source nnal/atb 的 set_env.sh，否则 torch_npu 的 libop_plugin_atb.so 找不到 libatb.so；
#   * torchaudio 与 CANN/驱动组合下会触发 `libgomp: cannot allocate memory in static TLS block`，
#     用 LD_PRELOAD 预载 libgomp 规避；
#   * 需要 sgl_kernel_npu（Ascend 算子包），无匹配预编译包时按 sgl-kernel-npu 仓 `python3 setup.py --arch-version 2201` 构建。
set -euo pipefail

MODEL_PATH="${1:?用法: $0 <模型目录> [额外 sglang 参数...]}"
shift || true

PORT="${PORT:-8000}"
TP="${TP:-1}"
MEM_FRACTION="${MEM_FRACTION:-0.80}"

echo "[preflight] 检查 Ascend 环境"
command -v npu-smi >/dev/null || { echo "✗ 未找到 npu-smi，非 Ascend 环境" >&2; exit 1; }
npu-smi info -t board -i 0 2>/dev/null | sed -n '1,12p' || npu-smi info | sed -n '1,20p'
echo "[preflight] ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"

# atb 的 set_env.sh 引用未定义的 ZSH_VERSION，与本脚本的 set -u 冲突
if [ -f "${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit}/../nnal/atb/set_env.sh" ]; then
  set +u; . "${ASCEND_HOME_PATH}/../nnal/atb/set_env.sh"; set -u
  echo "[preflight] sourced nnal/atb set_env.sh"
fi
export LD_PRELOAD="${LD_PRELOAD:-/lib/aarch64-linux-gnu/libgomp.so.1}"

python3 - <<'PY'
import os, sys
missing = []
for pkg in ("torch", "torch_npu", "sglang", "transformers"):
    try:
        m = __import__(pkg)
        print(f"  {pkg}=={getattr(m, '__version__', '?')}")
    except Exception as e:
        missing.append(f"{pkg}: {e}")
print("  device_count:", __import__("torch_npu").npu.device_count() if "torch_npu" not in " ".join(missing) else "n/a")
if missing:
    print("✗ 缺少依赖:\n  " + "\n  ".join(missing), file=sys.stderr)
    sys.exit(1)
PY

echo "[preflight] 检查权重完整性"
MODEL_PATH="${MODEL_PATH}" python3 - <<'PY'
import json, os, sys
root = os.environ["MODEL_PATH"]
idx = os.path.join(root, "transformer", "diffusion_pytorch_model.safetensors.index.json")
if not os.path.exists(idx):
    print(f"✗ 缺少 {idx}", file=sys.stderr); sys.exit(1)
with open(idx) as f:
    wm = json.load(f)["weight_map"]
shards = sorted(set(wm.values()))
missing = [s for s in shards if not os.path.exists(os.path.join(root, "transformer", s))]
print(f"  transformer shards: {len(shards)} 个, 缺失 {len(missing)}")
vis = os.path.join(root, "vision_encoder", "model.safetensors")
print(f"  vision_encoder/model.safetensors: {'ok' if os.path.exists(vis) else '缺失'}")
if missing or not os.path.exists(vis):
    sys.exit(1)
PY

echo "[launch] tp=${TP} port=${PORT} mem_fraction_static=${MEM_FRACTION}"
exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --device npu \
  --attention-backend ascend \
  --tp-size "${TP}" \
  --enable-multimodal \
  --mem-fraction-static "${MEM_FRACTION}" \
  --trust-remote-code \
  --disable-prefill-cuda-graph \
  --disable-decode-cuda-graph \
  --log-level info \
  --port "${PORT}" \
  "$@"
