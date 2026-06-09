#!/usr/bin/env bash
# Launch vLLM with pinned args for Llama-3.1-70B-Instruct.
# See configs/models/llama3_1_70b_simulator.yaml for the pinned arg set.
#
# STATUS: SKELETON. TODO before Phase-1 step 9:
# - TODO[start_vllm-1] pin vLLM version + Llama-3.1-70B HF revision
# - TODO[start_vllm-2] set --logprobs=20 so first-token logprobs are returned
# - TODO[start_vllm-3] set --seed so generation is deterministic under fixed seeds
# - TODO[start_vllm-4] set bf16 weights + bf16 KV cache, no quantization

set -euo pipefail

echo "TODO: implement vLLM server launch. See scripts/start_vllm_server.sh header." >&2
exit 2
