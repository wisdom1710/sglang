#!/usr/bin/env python3
"""对 Cosmos3 Nano Reasoner 的 OpenAI 兼容端点跑固定 prompt 集，落盘可对比结果。

同一脚本既用于 GPU 参考侧（vLLM / SGLang-CUDA），也用于 NPU 侧（SGLang-Ascend），
两次输出用 scripts/compare_results.py 对比即可得到精度报告里的 NPU-vs-GPU 段。

用法：
  python scripts/eval_reasoner.py \
      --base-url http://127.0.0.1:8000 \
      --model-path /path/to/Cosmos3-Nano \
      --tag gpu-reference \
      --output results/gpu.json

  python scripts/eval_reasoner.py --base-url http://127.0.0.1:8000 \
      --model-path /path/to/Cosmos3-Nano --tag npu-a3 --output results/npu.json

说明：
  * temperature=0、固定 seed、固定 max_tokens，尽量把随机性压到最低；
  * 图像用例用模型仓自带的 assets/example_reasoning_input.png（官方示例），
    通过 data URI 发送，不依赖 --allowed-local-media-path；
  * 结果里记录环境指纹（device / torch / torch_npu / sglang 版本），便于报告引用。
"""

import argparse
import base64
import json
import os
import platform
import sys
import time
import urllib.request

TEXT_PROMPTS = [
    {
        "id": "text_capability_short",
        "prompt": "Answer in one sentence: what does a KV cache store during LLM decoding?",
        "max_tokens": 128,
    },
    {
        "id": "text_reasoning_plan",
        "prompt": (
            "List three ordered steps for a robot arm to move a cup from a table "
            "to a shelf. Output only the numbered steps."
        ),
        "max_tokens": 256,
    },
]


def http_json(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def image_data_uri(path):
    ext = os.path.splitext(path)[1].lower().lstrip(".") or "png"
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    with open(path, "rb") as f:
        return f"data:image/{mime};base64," + base64.b64encode(f.read()).decode()


def build_messages(case, model_path):
    if case["modality"] == "text":
        return [{"role": "user", "content": case["prompt"]}]
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": case["_image_uri"]}},
                {"type": "text", "text": case["prompt"]},
            ],
        }
    ]


def fingerprint(model_path):
    fp = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "model_path": model_path,
    }
    try:
        import torch  # noqa

        fp["torch"] = torch.__version__
        fp["torch_npu"] = None
        try:
            import torch_npu  # noqa

            fp["torch_npu"] = torch_npu.__version__
        except Exception:
            pass
        fp["device"] = "npu" if os.environ.get("ASCEND_HOME_PATH") else str(
            getattr(torch, "device", lambda *_: "unknown")
        )
    except Exception as exc:  # pragma: no cover
        fp["torch_error"] = str(exc)
    for mod in ("sglang", "sgl_kernel", "transformers"):
        try:
            fp[mod] = __import__(mod).__version__
        except Exception:
            fp[mod] = None
    return fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model-path", required=True, help="本地模型目录（用于取官方 assets）")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--skip-image", action="store_true")
    args = ap.parse_args()

    cases = [dict(c, modality="text") for c in TEXT_PROMPTS]

    fewshot_prompt = os.path.join(args.model_path, "assets", "example_reasoning_prompt.json")
    fewshot_image = os.path.join(args.model_path, "assets", "example_reasoning_input.png")
    if not args.skip_image and os.path.exists(fewshot_prompt) and os.path.exists(fewshot_image):
        with open(fewshot_prompt) as f:
            cfg = json.load(f)
        cases.append(
            {
                "id": "official_image_reasoning",
                "modality": "image",
                "prompt": cfg["prompt"],
                "max_tokens": min(int(cfg.get("max_tokens", 4096)), args.max_tokens),
                "_image_uri": image_data_uri(fewshot_image),
            }
        )

    models = http_json(f"{args.base_url}/v1/models")
    served = [m["id"] for m in models.get("data", [])]
    model_id = served[0] if served else "default"

    out = {
        "tag": args.tag,
        "base_url": args.base_url,
        "served_models": served,
        "fingerprint": fingerprint(args.model_path),
        "cases": [],
    }

    for case in cases:
        payload = {
            "model": model_id,
            "messages": build_messages(case, args.model_path),
            "temperature": 0,
            "seed": 1234,
            "max_tokens": case.get("max_tokens", args.max_tokens),
        }
        t0 = time.time()
        resp = http_json(f"{args.base_url}/v1/chat/completions", payload)
        dt = time.time() - t0
        content = resp["choices"][0]["message"]["content"]
        usage = resp.get("usage", {})
        item = {
            "id": case["id"],
            "modality": case["modality"],
            "prompt": case["prompt"],
            "max_tokens": payload["max_tokens"],
            "output": content,
            "latency_s": round(dt, 4),
            "usage": usage,
        }
        out["cases"].append(item)
        print(f"[{args.tag}] {case['id']}: {dt:.2f}s, {len(content)} chars")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[write] {args.output}")


if __name__ == "__main__":
    main()
