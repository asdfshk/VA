# LLM Service (vLLM)

Self-hosted OpenAI-compatible LLM endpoint for the voice agent.
Serves on **`http://localhost:8080/v1`** to match `agent/agents.py`.

## Models

| Script            | Model                                                | Quant              | Weights | KV cache | Ctx  |
| :---------------- | :--------------------------------------------------- | :----------------- | :------ | :------- | :--- |
| `start-llama.sh`  | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` | AWQ INT4           | ~5.5 GB | ~4.5 GB  | 4096 |
| `start-qwen.sh`   | `cyankiwi/Qwen3.5-9B-AWQ-4bit`                       | compressed-tensors | ~7.5 GB | ~2.5 GB  | 2048 |

Both are instruct-tuned and work out of the box with the agent's
chat-style prompts. **Llama is the recommended default** for this
hardware — lighter footprint, more KV-cache headroom, and longer
default context. To swap models, edit `MODEL=` near the top of either
script.

> **Note on footprints:** despite the "AWQ-4bit" name, vLLM loads
> Qwen3.5-9B-AWQ-4bit in `compressed-tensors` format and the runtime
> footprint is ~7.5 GB, not the ~5 GB you'd expect from naive 4-bit math.
> The Llama-3.1 quant uses the standard `awq` kernel and is closer to
> that estimate, leaving more headroom for a longer KV cache (hence the
> higher default `MAX_LEN=4096`).

### GPU layout

Both scripts ship tuned for a **single 12 GB GPU** (RTX 3060 / 4070):

```
RTX 3060 (12 GB)                 Llama-3 8B    Qwen 9B
├── Parakeet STT                 ~1.5 GB       ~1.5 GB
├── System / driver              ~0.5 GB       ~0.5 GB
├── vLLM                         ~8.4 GB      ~10.0 GB
│       gpu-memory-utilization    0.70          0.80
│       ├── weights              ~5.5 GB       ~7.5 GB
│       └── KV cache             ~4.5 GB       ~2.5 GB
├── headroom                     ~1.6 GB        0 GB
└── ───────────────────────────────────────────────
    Total                       ~12.0 GB      ~12.0 GB
                                 ↑             ↑
                                 GPU TTS ok    CPU TTS only
```

**Run TTS in CPU mode** (`tts/start-cpu.sh`) when sharing the GPU with
Qwen. Llama leaves enough headroom (~1.6 GB) that you can keep
`tts/start-gpu.sh`. Kokoro on CPU is still real-time on a modern x86
box — usually a better trade than constantly OOM-ing.

If you have **two GPUs**, edit the start script:

- `CUDA_VISIBLE_DEVICES=1` (run LLM on the second card)
- `--gpu-memory-utilization 0.92`
- `MAX_LEN=4096` (or higher)

## Setup (one-time)

vLLM is heavy and CUDA-version-sensitive, so it lives in its own venv. Create one
inside this folder:

```bash
cd VA/llm

# Option A — using uv (recommended)
uv venv --python 3.12
uv pip install vllm

# Option B — using plain pip
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install vllm
```

If your CUDA version is < 12.4, follow the
[vLLM install matrix](https://docs.vllm.ai/en/latest/getting_started/installation.html)
to pick a compatible wheel.

## Running

```bash
cd VA/llm
source .venv/bin/activate     # only if you used Option B

./start-llama.sh              # Llama-3.1-8B-Instruct  (recommended)
# or
./start-qwen.sh               # Qwen3.5-9B  (strongest, tightest VRAM)
```

First run downloads model weights into `~/.cache/huggingface/`. Subsequent runs
boot in seconds. The server is ready when you see:

```
INFO:     Uvicorn running on http://localhost:8080
```

## Verifying

```bash
curl http://localhost:8080/v1/models
```

Should list whichever model you started.

## Note on `agents.py` model name

The `model=` argument in `agent/agents.py` is just a label passed through to the
OpenAI client — vLLM serves whichever model was loaded at startup, regardless of
that string. So you can leave `agents.py` as-is.

## Notes

- The original commands in the old `agent/start` notes file did **not** include
  `--port`, which means vLLM defaulted to port 8000. The agent expects 8080, so
  these scripts add `--port 8080` explicitly.
- To raise context (longer conversations, bigger KV cache), edit `MAX_LEN`
  near the top of the start script. With a single 12 GB card, Qwen3.5-9B
  is capped around 2048; the lighter Llama-3.1-8B-AWQ leaves more
  KV-cache headroom and ships with `MAX_LEN=4096`.

## Common errors

- **`NVMLError_InvalidArgument: Invalid Argument`** during startup → you set
  `CUDA_VISIBLE_DEVICES` to a GPU index that doesn't exist (e.g., `=1` on a
  single-GPU box). Use `nvidia-smi -L` to list real devices and pick a valid
  index.
- **`torch.cuda.OutOfMemoryError`** → another GPU process is hogging VRAM.
  Most common cause: Kokoro TTS started in GPU mode (`tts/start-gpu.sh`).
  Switch it to `tts/start-cpu.sh` and retry. Use `nvidia-smi` to spot
  zombie processes from previous failed runs.
- **`No available memory for the cache blocks` / `Available KV cache
  memory: -X.XX GiB`** → `--gpu-memory-utilization` is too low for the
  model. The negative number tells you how much more you need. Bump
  utilization up by `(extra_GB / total_GB)` — e.g. on a 12 GB card,
  raising from 0.55 → 0.80 adds ~3 GB of budget.
