#!/bin/bash
# Llama-3.1-8B-Instruct AWQ (INT4), served on http://localhost:8080
# Matches `agent/agents.py` (base_url="http://localhost:8080/v1")
#
# To switch back to the original solidrust base model, set:
#   MODEL="solidrust/Meta-Llama-3-8B-AWQ"
# (note: that's the BASE model, not chat-tuned — expect poor agent behavior)
#
# VRAM budget on a 12GB GPU (RTX 3060 / 4070), measured from real runs:
#   Total              12.0 GB
#   ────────────────────────
#   vLLM budget        8.4 GB   →  --gpu-memory-utilization 0.70
#       weights        5.37 GB
#       KV cache       2.16 GB  (≈17k tokens, ~4× concurrency at ctx 4096)
#       overhead       0.87 GB
#
#   Free for everything else  3.6 GB
#       Parakeet STT   1.5 GB
#       system/driver  0.5 GB
#       headroom       1.6 GB  (room for Kokoro GPU TTS if you want)
#
# Tuning notes:
#   - Floor: ~0.55 (anything lower → "Available KV cache memory: -X.XX GiB")
#   - 0.65 works fine if you need more space for other GPU users (~3× concurrency)
#   - 0.80 maximizes throughput but leaves only 2.4 GB for STT+system

export CUDA_VISIBLE_DEVICES=0

MODEL="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
MAX_LEN=4096

vllm serve ${MODEL} \
    --host localhost \
    --port 8080 \
    --trust-remote-code \
    --dtype float16 \
    --quantization awq \
    --language-model-only \
    --enable-prefix-caching \
    --max-model-len ${MAX_LEN} \
    --enforce-eager \
    --gpu-memory-utilization 0.60 \
    --max-num-batched-tokens ${MAX_LEN}
