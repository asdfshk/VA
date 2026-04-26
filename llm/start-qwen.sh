#!/bin/bash
# Qwen3.5-9B AWQ-4bit, served on http://localhost:8080
# Matches `agent/agents.py` (base_url="http://localhost:8080/v1")
#
# VRAM budget on a 12GB GPU (RTX 3060 / 4070):
#   Total              12.0 GB
#   Parakeet STT      - 1.5 GB
#   System / driver   - 0.5 GB
#   ────────────────────────
#   vLLM budget       ~10.0 GB  →  --gpu-memory-utilization 0.80
#
#   Of that:  model weights    ~7.55 GB
#             KV cache         ~2.45 GB  (enough for ctx 2048)
#
# WARNING: This assumes Kokoro TTS is running on CPU (tts/start-cpu.sh).
# If TTS is on GPU it'll add another ~1.5 GB and you'll OOM. In that case
# either move TTS to CPU or lower MAX_LEN to 1024.
#
# If you have a second GPU, set CUDA_VISIBLE_DEVICES=1 and you can raise
# --gpu-memory-utilization to 0.92 + MAX_LEN to 4096.

export CUDA_VISIBLE_DEVICES=0

MAX_LEN=2048

vllm serve cyankiwi/Qwen3.5-9B-AWQ-4bit \
    --host localhost \
    --port 8080 \
    --trust-remote-code \
    --dtype bfloat16 \
    --language-model-only \
    --enable-prefix-caching \
    --max-model-len ${MAX_LEN} \
    --enforce-eager \
    --gpu-memory-utilization 0.80 \
    --max-num-batched-tokens ${MAX_LEN} \
    --default-chat-template-kwargs '{"enable_thinking": false}'
