<h1 align="center">Inkling-2-Mini (FITQ 4.70 bpw) on 1× CMP 170HX (64 GB)</h1>

<p align="center">
  <sub>by <a href="https://x.com/Morrowmake">Morrowmake</a> · <code>1× 64 GB</code> CMP 170HX (<code>sm_80</code>) · TensorFold 1.3.7</sub>
  <br><br>
  <a href="https://x.com/Morrowmake" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20on%20X-@Morrowmake-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow @Morrowmake on X" height="28" /></a>
  <a href="https://github.com/Morrowmake/fitq" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/FITQ%20Format-Spec%20%26%20Vectors-D97706?style=for-the-badge" alt="FITQ Format Specification" height="28" /></a>
</p>

<p align="center">
  <img src=".github/sparkdash-inkling2-4p70bpw-1x170hx.webp" alt="Inkling-2-Mini 4.70 bpw sparkDash Benchmark on 1× CMP 170HX (250 W)" width="100%" />
</p>

Dockerized serving recipe for **[`Morrowmake/Inkling-2-Mini-FITQ-4.70bpw-Morrowmake`](https://huggingface.co/Morrowmake/Inkling-2-Mini-FITQ-4.70bpw-Morrowmake)** (`15.903 GB`) with the standalone **[`Morrowmake/Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake`](https://huggingface.co/Morrowmake/Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake)** drafter (`500.4 MB`) on a `64 GB` CMP 170HX (or `A100` / `64 GB+` GPU) using **TensorFold 1.3.7** (`420bd93fbe` + [`patches/`](patches/)).

> **Have a `24 GB` GPU (`RTX 3090`)?** See [`Morrowmake/Inkling-2-Mini-RTX-3090-TensorFold`](https://github.com/Morrowmake/Inkling-2-Mini-RTX-3090-TensorFold) (`2.89 bpw`, `10.10 GB`).
>
> **Hardware status:** Hardware testing and tuning cover **NVIDIA Ampere (`sm_80` / `sm_86`)** only. Newer NVIDIA GPUs (`sm_89` / `sm_120` / `sm_121`) and Apple Silicon (`Metal`) are not yet hardware-tested or tuned.

---

## Quick Start

```bash
git clone https://github.com/Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold.git
cd Inkling-2-Mini-CMP-170HX-TensorFold
./start.sh
```

On the first run, `./start.sh` automatically runs `./scripts/prepare.sh` to:
1. Build `tensorfold-fitq:420bd93-sm80` from pinned upstream TensorFold (`420bd93fbec9b019e5c3b3f3b317e9169892e963`) + `patches/0001`–`0010` using pinned Zig `0.17.0` and `libtfgrammar.so` (`xgrammar v0.2.8`).
2. Download the model and DFlash2 drafter into `$HOME/models/hf/` via resumable `curl` (`HF_TOKEN` is sent if set) and verify `FITQ` magic bytes and pinned SHA-256 checksums.
3. Validate serving flags, launch the container on `GPU 0` (`3 × 256K` context, `int8` KV, `8.8 GiB` GPU prompt cache, `24/24` IMMA prefill cache, DFlash2), wait for `/health`, and run a live `/v1/chat/completions` smoke test.

Stop cleanly with `./stop.sh`. Preview the Docker command without launching via `DRY_RUN=1 ./start.sh`.

```bash
curl -s http://127.0.0.1:8000/v1/models

curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling2-mini",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "max_tokens": 512
}'
```

---

## Requirements

- Linux host with Docker and the NVIDIA Container Toolkit (`--gpus`)
- `1× 64 GB` NVIDIA GPU (`CMP 170HX` / `A100` / `sm_80`)
- `>= 15 GB` free disk under Docker root for the image build + `~17 GB` for checkpoints
- `>= 8 GiB` free host RAM (`HOST_MEM_FLOOR_GIB=8`)

---

## Presets & VRAM Sizing (`64 GB` HBM)

On a `64 GB` CMP 170HX, TensorFold allocates `23.3 GiB` (`24 / 24` layers) for the persistent `u8 IMMA` prefill cache alongside the `14.81 GiB` target weights, `0.48 GiB` DFlash2 drafter, and runtime scratch, and scales the prefill cache down to `12 / 24` core layers (`11.4 GiB`) when larger KV pools are requested. TensorFold pre-allocates `PARALLEL × CONTEXT` upfront and assigns all remaining VRAM to the GPU prompt cache.

| Preset | Command | Active Streams (`PARALLEL × CONTEXT`) | Leftover GPU Prompt Cache |
|---|---|---|---:|
| **`3 × 256K` `int8` KV *(default)*** | `./start.sh` | `3 × 256K` (`4.60 GiB`/stream, `24/24` IMMA cache) | `8.8 GiB` |
| **`2 × 256K` `int8` KV** | `PARALLEL=2 CONTEXT=262144 ./start.sh restart` | `2 × 256K` (`4.60 GiB`/stream, `24/24` IMMA cache) | `~13.4 GiB` |
| **`8 × 128K` `int8` KV** | `PARALLEL=8 CONTEXT=131072 ./start.sh restart` | `8 × 128K` (`~2.5 GiB`/stream, `24/24` IMMA cache) | `2.2 GiB` |

---

## Quality Evaluation

| Metric | FITQ `4.70 bpw` (`15.90 GB`) | `TFQ3` (`16.76 GB`) | Original (`20.19 GB`) | FITQ vs `TFQ3` |
|---|---:|---:|---:|---:|
| Disk size | `15.903 GB` | `16.755 GB` | `20.19 GB` | `-5.1%` smaller |
| Open domains (`6 / 6`, `1.35M` tokens) KL | `0.004978` (`97.56%` top-1) | `0.006810` (`97.10%`) | `0.000000` | `-26.89%` |
| External one-shot (`240` docs, `1.03M` tokens) KL | `0.004213` (`98.40%` top-1, `217/240` wins) | `0.004937` (`98.20%`) | `0.000000` | `-14.66%` |
| `MBPP+` (`730` items, Pass@1) | `75.75%` (`553 / 730`) | `74.66%` | `75.21%` | `+1.10 pp` |
| `BFCL v3` (`1,695` items, Live AST) | `78.05%` (`1,323 / 1,695`) | `77.40%` | `77.99%` | `+0.65 pp` |
| `GPQA Diamond 64K` (`792`, `avg@4`) | `84.34%` (`pass@4 90.40%`) | `84.72%` (`90.40%`) | `86.49%` (`92.42%`) | `-0.38 pp` *(within 95% CI)* |

---

## Performance (`1× CMP 170HX`, `64 GB`, `250 W` Stock, `4.70 bpw`, `--kv-cache int8`, DFlash2)

### `sparkDash PrefillBench` (`4K–256K`, `--context 266240 --parallel 1`, `16.0 GiB` prompt cache, `24/24` IMMA cache)

| Context | Actual Prompt Tokens | Prefill Speed (tok/s) | Median TTFT |
|---|---:|---:|---:|
| `4K` | `4,128` | `10,976.9` | `0.43 s` |
| `8K` | `8,222` | `10,503.0` | `0.84 s` |
| `16K` | `16,414` | `10,213.8` | `1.66 s` |
| `32K` | `32,798` | `9,316.1` | `3.58 s` |
| `64K` | `65,566` | `7,817.9` | `8.44 s` |
| `128K` | `131,105` | `5,898.3` | `22.28 s` |
| `256K` | `262,174` | `3,956.1` | `66.33 s` |

### `sparkDash DecodeBench` (`C1–C8` at `128K`, `--context 131072 --parallel 8 --thinking-budget 1 --top-k 20`, `24/24` IMMA cache)
`45 / 45` streams OK (`0` failures; `100%` direct content on first token):

| Concurrency | Prose — Aggregate *(Mean / user)* | Code — Aggregate *(Mean / user)* | Structured — Aggregate *(Mean / user)* |
|---:|---:|---:|---:|
| `1` | `231.6 tok/s` *(231.6)* | `374.9 tok/s` *(374.9)* | `485.9 tok/s` *(485.9)* |
| `2` | `281.4 tok/s` *(144.8)* | `457.2 tok/s` *(240.2)* | `745.2 tok/s` *(372.7)* |
| `4` | `342.3 tok/s` *(94.1)* | `487.0 tok/s` *(167.8)* | `972.5 tok/s` *(243.2)* |
| `8` | `501.5 tok/s` *(70.5)* | `798.3 tok/s` *(113.1)* | `1,433.9 tok/s` *(179.4)* |

### Checks & Reference Measurements
- **Same-engine batch speed vs `TFQ3` (`--no-drafts`):** `530–562 tok/s` (FITQ `4.70 bpw`) vs `58–135 tok/s` (`TFQ3`) — `4.0×–9.2×` faster.
- **Power-capped `180 W` reference:** `2K / 16K / 32K / 128K` prefill `9,240 / 8,613 / 7,988 / 5,489 tok/s`; DFlash2 decode (`1u / 4u / 8u / 16u`) `274.1 / 519.3 / 738.8 / 837.0 tok/s`.
- **Long-context verification:** `8 / 8` Needle-in-a-Haystack PASS across `64K` and `200K` in both `BF16` and `--kv-cache int8`. At `204K` context with DFlash2, cached multi-turn TTFT is `268.8–288.0 ms` with `206.8 tok/s` decode and `6 / 6` turns (`1,320 / 1,320` tokens) bit-identical (`OFF` vs DFlash2).
- **Parity & shutdown:** `16 / 16` greedy replies bit-identical (`OFF 1u == OFF 16u == DFlash2 1u` and `250 W == 180 W`); `10 / 10` clean `SIGTERM` exits (`rc=0`).

---

## Configuration & Environment Overrides

All settings live in [`scripts/config.sh`](scripts/config.sh) and can be overridden via environment variables or a local `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `GPU_ID` | `0` | Host GPU index passed to Docker `--gpus device=$GPU_ID` |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Listen address and port |
| `CONTEXT` / `PARALLEL` | `262144` / `3` | Window length and concurrent stream slots |
| `KV_DTYPE` | `int8` | Global KV cache precision (`int8` or `bf16`) |
| `DRAFTS` | `1` | `1` enables DFlash2 (`--drafter`), `0` passes `--no-drafts` |
| `THINKING` / `REASONING_EFFORT` | `1` / *(unset)* | Thinking mode toggle and effort override |
| `VISION` / `VISION_URLS` | `0` / `0` | Enable vision tower (`--vision`, `--vision-urls`) |
| `PROMPT_CACHE_GIB` | *(auto)* | Cap GPU prompt cache size in GiB |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `1` | VRAM reserve in GiB |
| `TENSORFOLD_API_KEY` | *(unset)* | Optional bearer token for the API (passed into container by name only) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for `scripts/fetch.sh` |
| `MODEL_DIR` / `DRAFTER_DIR` | `$HOME/models/hf/...` | Local checkpoint directories |

Extra CLI arguments passed to `./start.sh` are appended to `tensorfold-native serve` after the defaults.

---

## Layout & Licence

- [`start.sh`](start.sh) / [`stop.sh`](stop.sh) — Container lifecycle, pre-flight checks, smoke test, and graceful shutdown
- [`scripts/`](scripts/) — [`config.sh`](scripts/config.sh), [`prepare.sh`](scripts/prepare.sh), [`fetch.sh`](scripts/fetch.sh), [`banner.sh`](scripts/banner.sh)
- [`patches/`](patches/) — `0001`–`0007` bit-exact upstream patches + `0008`–`0010` FITQ, `--kv-cache int8`, and gated kernel patches
- **Licence:** Apache License 2.0 (`Copyright 2026 Morrowmake`, see [`LICENSE`](LICENSE)).
