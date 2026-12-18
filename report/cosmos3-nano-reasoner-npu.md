# Cosmos3-Nano Reasoner on Ascend NPU — accuracy report

Model: `nvidia/Cosmos3-Nano`, revision `45666784803b3a7ad577e0def405f9afcc3bddb2`
Scope: **Reasoner (text/understanding) tower only**; the generation (diffusion) tower is out of scope.
PR: https://github.com/sgl-project/sglang/pull/54305 (**merged** 2026-12-18; merge commit `405192e3fd0ecdc1c429e72d3ace0754a690e306`)
Upstream base: `sgl-project/sglang` `main` @ `66935fd0a41d`

## 1. What changed

| File | Change |
| --- | --- |
| `python/sglang/srt/configs/model_config.py` | `multimodal_model_archs` += `Cosmos3ForConditionalGeneration` |
| `python/sglang/test/ascend/test_ascend_utils.py` | += `COSMOS3_NANO_REASONER_WEIGHTS_PATH` |
| `test/manual/ascend/vlm_models/test_npu_cosmos3_nano_reasoner.py` | new manual NPU case: MMMU gate + text-only smoke (not CI-registered; the checkpoint is not on the CI runners) |

No model inference code changed: `Cosmos3ForConditionalGeneration` already inherits
`Qwen3VLForConditionalGeneration`, whose CUDA-only branches are guarded by `device.type == "cuda"`,
and the NPU path (`forward_with_npu_graph`, `ViTNpuGraphRunner`) already exists.

## 2. Checkpoint layout and weight boundary

The checkpoint is a diffusers bundle holding two towers:

- understanding tower: LLM in `transformer/diffusion_pytorch_model-0000{1..7}-of-00007.safetensors`,
  ViT in `vision_encoder/model.safetensors`;
- generation tower: `vae/`, `sound_tokenizer/`, plus generation weights interleaved into the *same*
  7 shards (cannot be trimmed per file).

Per-key replay of `hf_to_sglang_mapper` over the full index:

| group | input keys | kept | dropped |
| --- | --- | --- | --- |
| LLM (`transformer/`) | 814 | 399 | 415 (all generation tower) |
| vision (`vision_encoder/`) | 351 | 351 | 0 |
| wrongly dropped understanding keys | — | — | 0 |

Dropped pool: 216 dual-stream attention projections (`add_q/k/v_proj`, `to_add_out`,
`norm_added_q/k`), 181 `*_moe_gen` norms/MLP, 8 diffusion head, 10 audio/action heads.

## 3. Environment

cannlab A3 `IT22HMDA_4_S` (2x Ascend910/910C 64G, single card used), aarch64 40c/229G,
CANN 9.1.0 + nnal/atb 9.1.0, torch 2.10.0+cpu, torch_npu 2.10.0.post7, transformers 5.19.0,
sglang built from this PR branch (`pyproject_npu.toml`), `sgl_kernel_npu` built from source
(`python3 setup.py --arch-version 2201`), `--tp-size 1 --context-length 32768`.

## 4. Results

| metric | GPU reference | NPU (A3) |
| --- | --- | --- |
| weight load | — | 6.78 s, 16.75 GB resident (understanding tower only; full checkpoint would be ~30 GB) |
| KV cache | — | 231424 tokens (`--mem-fraction-static 0.80`) |
| text-only smoke (`17 * 23`) | pending | `391` |
| text capability probe | pending | correct, 30 tokens / 3.27 s |
| official image prompt (flower -> red bottle) | pending | 4-step plan, 176 image tokens / 3.43 s |
| GSM8K, 100 samples | pending | **0.85** |
| MMMU, 100 samples, `max_tokens=30` | pending | **0.32** (Art 0.40 / Business 0.37 / Tech 0.28) |
| upstream case `test_text_reasoning_smoke` | — | **pytest passed** (48.3 s incl. server start) |

## 5. Limitations

- **A3 only.** A5 (`Ascend950PR`) needs an out-of-band jump token; per the issue, one platform is enough.
  A5 is not tested.
- **No GPU reference numbers.** ModelScope does not host `nvidia/Cosmos3-Nano` (model API returns
  `record not found`) and no GPU was available here, so the reference column is left empty instead of
  being filled with guesses. Evidence is instead: the official example agreement above, and the
  sibling `test_npu_qwen3_vl_8b_instruct.py` baseline for the same Qwen3-VL-8B text tower.
- **MMMU gate stays at 0.2.** The measured 0.32 comes from one run and the eval caps generation at
  `max_tokens=30`, so it is a floor, not a stable threshold.

## 6. Environment issues found (not model bugs)

| symptom | cause | workaround used |
| --- | --- | --- |
| `ImportError: guard_or_false` | sglang main needs torch >= 2.10 (`torch.fx...symbolic_shapes`) | upgraded torch/torch_npu to 2.10.0 / 2.10.0.post7 |
| `libatb.so: cannot open shared object file` | `nnal/atb` set_env not sourced; that script trips `set -u` (`ZSH_VERSION`) | source it with `set +u` |
| `libgomp.so.1: cannot allocate memory in static TLS block` | torchaudio + CANN/driver combo | `LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1` |
| `vector core exception`, `fault kernel_name=_row_argmax_kernel` | `row_argmax` defaults to its Triton path, but `triton_ascend 3.2.1` does not match torch 2.10 | local run used `impl="torch_native"`; CI should use the Triton from the Ascend install matrix |
| MMMU dataset prep hangs | `huggingface_hub` Xet transfer stalls through hf-mirror | `HF_HUB_DISABLE_XET=1` |

## 7. Reproduce

```bash
# 0) device: CANN + nnal/atb sourced, torch 2.10 + torch_npu 2.10, sgl_kernel_npu installed
# 1) weights (~30.6 GB, hf-mirror)
bash scripts/download_model.sh /path/to/Cosmos3-Nano
# 2) serve (tp=1, ctx 32768)
bash scripts/run_npu_server.sh /path/to/Cosmos3-Nano
# 3) fixed prompt set: text + official image example
python scripts/eval_reasoner.py --base-url http://127.0.0.1:8000 \
    --model-path /path/to/Cosmos3-Nano --tag npu-a3 --output results/npu_a3.json
# 4) the upstream case itself
python -m pytest test/manual/ascend/vlm_models/test_npu_cosmos3_nano_reasoner.py -v
```

Scripts and raw logs: https://github.com/wisdom1710/sglang/tree/npu/cosmos3-assets

## 8. `sglang-npu-adapter` usage evidence

The adaptation was driven by the `sglang-npu-adapter` skill; the images below are real terminal
output from the skill's own scripts and analysis artifacts.

![Step 5 gate and adapter state](https://raw.githubusercontent.com/wisdom1710/sglang/npu/cosmos3-assets/evidence/screenshots/01-skill-step5-gate-v2.png)

![Weight-mapping verification over the real checkpoint index](https://raw.githubusercontent.com/wisdom1710/sglang/npu/cosmos3-assets/evidence/screenshots/02-skill-weight-mapping-check-v2.png)

![Stage progress in the skill's task plan](https://raw.githubusercontent.com/wisdom1710/sglang/npu/cosmos3-assets/evidence/screenshots/03-skill-task-plan-progress-v2.png)


## 9. Merge evidence

- PR (Merged): https://github.com/sgl-project/sglang/pull/54305
- Merge commit: https://github.com/sgl-project/sglang/commit/405192e3fd0ecdc1c429e72d3ace0754a690e306

![PR #54305 merged](https://raw.githubusercontent.com/wisdom1710/sglang/npu/cosmos3-assets/evidence/screenshots/04-pr-54305-merged-github.png)

![Merge commit 405192e on main](https://raw.githubusercontent.com/wisdom1710/sglang/npu/cosmos3-assets/evidence/screenshots/05-merge-commit-405192e.png)
