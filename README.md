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
1. Build `tensorfold-fitq:420bd93-sm80` from pinned upstream TensorFold (`420bd93fbec9b019e5c3b3f3b317e9169892e963`) + `patches/0001`–`0019` using pinned Zig `0.17.0` and `libtfgrammar.so` (`xgrammar v0.2.8`).
2. Download the model and DFlash2 drafter into `$HOME/models/hf/` via resumable `curl` (`HF_TOKEN` is sent if set) and verify `FITQ` magic bytes and pinned SHA-256 checksums.
3. Validate serving flags, launch the container on `GPU 0` (`8 × 256K` context, `int8` KV, `~8.6 GiB` GPU prompt cache, DFlash2), wait for `/health`, and run a live `/v1/chat/completions` smoke test.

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

On a `64 GB` CMP 170HX, the `14.81 GiB` target weights, `0.48 GiB` DFlash2 drafter, and runtime scratch leave `~41 GiB` of HBM for KV cache and prefix caching (fused in-register FITQ prefill GEMMs use `0 GiB` of shadow weight cache). TensorFold pre-allocates `PARALLEL × CONTEXT` upfront and assigns remaining VRAM to the GPU prompt cache.

| Preset | Command | Active Streams (`PARALLEL × CONTEXT`) | Leftover GPU Prompt Cache |
|---|---|---|---:|
| **`8 × 256K` `int8` KV *(default)*** | `./start.sh` | `8 × 256K` (`4.60 GiB`/stream, `2.1M` total KV tokens) | `~8.6 GiB` |
| **`6 × 256K` `int8` KV** | `PARALLEL=6 CONTEXT=262144 ./start.sh restart` | `6 × 256K` (`4.60 GiB`/stream) | `16.0 GiB` |
| **`16 × 128K` `int8` KV** | `PARALLEL=16 CONTEXT=131072 ./start.sh restart` | `16 × 128K` (`2.57 GiB`/stream) | `4.4 GiB` |
| **`8 × 128K` `int8` KV** | `PARALLEL=8 CONTEXT=131072 ./start.sh restart` | `8 × 128K` (`2.57 GiB`/stream) | `16.0 GiB` |
| **`1 × 1M` `int8` KV** | `PARALLEL=1 CONTEXT=1048576 PROMPT_CACHE_GIB=32 ./start.sh restart` | `1 × 1,048,576` (`~16.8 GiB` KV) | `~25-32 GiB` |

On `80 GB` unlocked CMP 170HX / A100 cards, `~57 GiB` remains after weights and scratch — supporting higher concurrency (e.g. `PARALLEL=12 CONTEXT=262144` in `int8` KV, or `KV_DTYPE=bf16 PARALLEL=6 CONTEXT=262144` in lossless `BF16` KV) with larger GPU prompt cache headroom.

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

### `sparkDash PrefillBench` (`4K–256K`, `--context 266240 --parallel 1`, `20.3 GiB` prompt cache)

| Context | Actual Prompt Tokens | Prefill Speed (tok/s) | Median TTFT |
|---|---:|---:|---:|
| `4K` | `4,129` | `10,399.5` | `0.45 s` |
| `8K` | `8,223` | `9,888.9` | `0.89 s` |
| `16K` | `16,417` | `9,616.9` | `1.76 s` |
| `32K` | `32,801` | `8,791.2` | `3.79 s` |
| `64K` | `65,568` | `7,437.8` | `8.87 s` |
| `128K` | `131,106` | `5,687.1` | `23.11 s` |
| `256K` | `262,177` | `3,893.6` | `67.39 s` |

### `sparkDash DecodeBench` (`C1–C16` at `128K`, `--context 131072 --parallel 16 --thinking-budget 1 --top-k 20`, 3-run median)
`279 / 279` streams OK (`0` failures; `4.4 GiB` prompt cache; `100%` direct content on first token):

| Concurrency | Prose — Aggregate *(Mean / user)* | Code — Aggregate *(Mean / user)* | Structured — Aggregate *(Mean / user)* |
|---:|---:|---:|---:|
| `1` | `211.3 tok/s` *(211.3)* | `312.1 tok/s` *(312.1)* | `481.1 tok/s` *(481.1)* |
| `2` | `270.6 tok/s` *(141.1)* | `495.8 tok/s` *(249.1)* | `740.1 tok/s` *(370.1)* |
| `4` | `376.5 tok/s` *(102.7)* | `494.2 tok/s` *(154.3)* | `967.2 tok/s` *(241.8)* |
| `8` | `531.5 tok/s` *(72.2)* | `608.7 tok/s` *(112.7)* | `1,430.0 tok/s` *(179.0)* |
| `16` | `697.9 tok/s` *(47.0)* | `806.1 tok/s` *(67.6)* | `1,665.2 tok/s` *(104.2)* |

### Checks & Reference Measurements
- **Same-engine batch speed vs `TFQ3` (`--no-drafts`):** `530–562 tok/s` (FITQ `4.70 bpw`) vs `58–135 tok/s` (`TFQ3`) — `4.0×–9.2×` faster.
- **Power-capped `180 W` reference:** `4K / 16K / 32K / 128K / 256K` prefill `8,226 / 7,779 / 7,230 / 4,817 / 3,315 tok/s`; DFlash2 decode (`1u / 4u / 8u / 16u`) `274.1 / 519.3 / 738.8 / 837.0 tok/s`.
- **Long-context verification:** `8 / 8` Needle-in-a-Haystack PASS across `64K` and `200K` in both `BF16` and `--kv-cache int8`. At `204K` context with DFlash2, cached multi-turn TTFT is `268.8–288.0 ms` with `206.8 tok/s` decode and `6 / 6` turns (`1,320 / 1,320` tokens) bit-identical (`OFF` vs DFlash2).
- **Parity & shutdown:** `16 / 16` greedy replies bit-identical (`OFF 1u == OFF 16u == DFlash2 1u` and `250 W == 180 W`); `10 / 10` clean `SIGTERM` exits (`rc=0`).

<details>
<summary><b>Community Measurements: FF-Unlocked CMP 170HX (<code>128 SM</code> / <code>64 GiB</code> 8-FBP, PCIe Gen3×16, <code>180 W</code> &amp; <code>250 W</code>)</b></summary>

Measured with default `8 × 256K` `int8` KV, `DFlash2` ON, `PROMPT_CACHE_GIB=0` for cold prefill (`T=0`, unique nonce, `max_tokens=1`, median of runs 2–4):

| Context | `180 W` Cold Prefill (`128 SM`, TTFT) | `250 W` Cold Prefill (`128 SM`, TTFT) | Parallel `2u / 4u / 8u` (`180 W` → `250 W`) |
|---|---:|---:|---:|
| `4K` | `10,106 tok/s` (`0.41 s`) | **`11,807 tok/s`** (`0.35 s`) | `10.15–10.18K` → **`11.83–11.86K tok/s`** |
| `8K` | `10,452 tok/s` (`0.78 s`) | **`12,167 tok/s`** (`0.67 s`) | — |
| `16K` | `10,283 tok/s` (`1.59 s`) | **`12,022 tok/s`** (`1.36 s`) | `10.20K` → **`12.05–12.07K tok/s`** |
| `32K` | `9,613 tok/s` (`3.41 s`) | **`11,279 tok/s`** (`2.90 s`) | `9.52K` → **`11.28–11.29K tok/s`** |
| `64K` | `8,340 tok/s` (`7.85 s`) | **`9,813 tok/s`** (`6.67 s`) | — |
| `128K` | `6,584 tok/s` (`19.89 s`) | **`7,774 tok/s`** (`16.84 s`) | — |

- **Thermals (sustained clocks):** `180 W` median `990 MHz` (max `65 °C` core / `72 °C` HBM); `250 W` median `1,200 MHz` (max `73 °C` core / `76 °C` HBM).
- **Verification (`180 W`, default `8.4 GiB` GPU prompt cache):** `T=0` determinism (`3/3`), streaming == non-streaming, tool call + round-trip, and thinking split all PASS; `15 / 15` (`8K–200K`) needle codes retrieved; `53 / 54` (`98.1%`) on a 54-task concurrent (`conc=8`) tool-using coding agent suite in `107.3 s` (`29.6 tasks/min`, `0` errors).

</details>

<details>
<summary><b>Opt-In <code>MODEL_PRESET=v103</code> + <code>patches/0014</code>–<code>0019</code> (<code>FITQ v1.0.3-selfcalib</code> + <code>WiSE70-BF16</code> <code>B=16</code>, <code>180 W</code> &amp; <code>250 W</code>)</b></summary>

`patches/0014`–`0019` add compact `TOK=16` direct-from-sW MoE (`TF_FITQ_TOK16_MIN`), `block_size <= 16` / `layers <= 8` DFlash2 CUDA support with adaptive `S=1` windowing and shared-round `K` capping (`TF_INKLING2_DFLASH2_SHARED_MAX_K`), batched `loop_round` CUDA step graphs + mixed-code `attn_multi` `rot_256_8` fusion + TC router in `loop_round`, and bit-exact fused `router_topk_selfplan_t16` for `2..16` rows. Related upstream TensorFold PRs: [`ashhart/TensorFold#7633`](https://github.com/ashhart/TensorFold/pull/7633) and [`ashhart/TensorFold#7634`](https://github.com/ashhart/TensorFold/pull/7634).

Default checkpoints remain Morrowmake's pinned FITQ `4.70 bpw` + `6.00 bpw` DFlash2. To opt into the `FITQ v1.0.3` self-calibrated target ([`cambash23/Inkling-2-Mini-FITQ-4.70bpw-v103-selfcalib`](https://huggingface.co/cambash23/Inkling-2-Mini-FITQ-4.70bpw-v103-selfcalib), Apache-2.0) and 5-layer `B=16` `WiSE-FT` 70/30 drafter ([`cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16), Apache-2.0, distilled from Inco AI's base using [`shanedertrain/photon-forge`](https://github.com/shanedertrain/photon-forge)):

```bash
MODEL_PRESET=v103 PARALLEL=16 CONTEXT=131072 ./start.sh restart
```

Measured solo-chassis on FF-unlocked CMP 170HX (`80 GiB` `122 SM` `1728 MHz` HBM and `64 GiB` `128 SM` `1458 MHz` HBM, `T=0`, `int8` KV, `TF_INKLING2_DFLASH2_SHARED_MAX_K=7`):

| Workload (`MODEL_PRESET=v103`) | `180 W` `64 GiB` (`0014`–`0019`) | `180 W` `80 GiB` (`0014`–`0019`) | `250 W` Ref `80 GiB` (`0014`–`0017`) |
|---|---:|---:|---:|
| **`c=1` (`8×256K`)** struct / code / prose | `398.4 / 280.7 / 237.0` | **`421.7 / 296.6 / 256.1`** | `445.3 / 320.7 / 292.4` |
| **`c=4` (`8×256K`)** struct / code / prose | `849.0 / 441.2 / 480.9` | **`889.7 / 479.2 / 518.0`** | `956.2 / 507.7 / 529.7` |
| **`c=8` (`8×256K`)** struct / code / prose | **`1,363.4 / 709.5 / 755.8`** | **`1,337.2`** (`1,448` pk) `/ 753.3 / 800.1` | `1,505.6 / 806.9 / 790.6` |
| **`c=16` (`16×128K`)** struct / code / prose | fits `59.9 GiB` | **`1,785.1`** (`1,875.2` pk) `/ 954.5 / 1,066.3` | `1,830.2` (`1,852` pk) `/ 1,090.1 / 1,140.3` |
| **Prefill `4K` / `32K`** | **`9,471 / 9,157`** | `8,590 / 8,163` | `10,984 / 10,501` (`11,269 / 11,021` on `64 GiB`) |
| **`1M` context (`PROMPT_CACHE_GIB=32`)** | `1×1M` PASS (`78.5` dec) | `100%` needle PASS (`94.3` dec @ `1M`, `127.0` @ `524K`) | `170.6` dec / `2,957` pf @ `524K` (`2×1M`) |
| **`Easy-54` coding suite (`conc=8`, `low`)** | — | **`54 / 54`** in **`89.5 s`** (`36.19 tasks/min`, `+19.4%`) | `CORE6`: **`5/6`** (`37/38` tests, `207.0 tok/s` e2e) |

Parity & quality gates (`8/8 PASS`): `100%` bit-exact `TF_INKLING2_FUSE_ROUTER_PLAN=0/1` token parity; `0` failures across all concurrent cells.

Credits for the `v103` checkpoints, evaluation methodology, and kernel work: **Morrowmake** (`fitq v1.0.3`, CMP 170HX TensorFold stack), **Ash Hart & TensorFold contributors**, **Thinking Machines Lab**, **Inco AI**, **Wortsman et al.** (`WiSE-FT`), **Mia's AI Lab (`@MiaAI_lab`)**, **0xSero / Sybil Solutions**, **`lotar/inkling-2-mini-rtx`** (`Easy-54`/`CORE6` coding-agent benchmark methodology), and the **CMP 170HX unlock community**.

</details>

---

## Configuration & Environment Overrides

All settings live in [`scripts/config.sh`](scripts/config.sh) and can be overridden via environment variables or a local `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `GPU_ID` | `0` | Host GPU index passed to Docker `--gpus device=$GPU_ID` |
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` | Passed into container so `GPU_ID` matches `nvidia-smi` on mixed-SM unlocked rigs |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Listen address and port |
| `CONTEXT` / `PARALLEL` | `262144` / `8` | Window length and concurrent stream slots |
| `KV_DTYPE` | `int8` | Global KV cache precision (`int8` or `bf16`) |
| `DRAFTS` | `1` | `1` enables DFlash2 (`--drafter`), `0` passes `--no-drafts` |
| `THINKING` / `REASONING_EFFORT` | `1` / *(unset)* | Thinking mode toggle and effort override |
| `VISION` / `VISION_URLS` | `1` / `0` | Enable vision tower (`--vision`, `--vision-urls`; pass `VISION=0` for text-only) |
| `PROMPT_CACHE_GIB` | *(auto)* | Cap GPU prompt cache size in GiB |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `1` | VRAM reserve in GiB |
| `TENSORFOLD_API_KEY` | *(unset)* | Optional bearer token for the API (passed into container by name only) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for `scripts/fetch.sh` |
| `MODEL_PRESET` | `default` | `default` (Morrowmake `4.70 bpw` + `6.00 bpw` B=8) or `v103` (`v1.0.3-selfcalib` + `WiSE70-BF16` B=16) |
| `MODEL_DIR` / `DRAFTER_DIR` | `$HOME/models/hf/...` | Local checkpoint directories |
| `TF_INKLING2_DFLASH2_SHARED_MAX_K` | *(auto; `7` in `v103`)* | Cap shared-round draft tokens (`1..15`) for high-concurrency `B=16` serving |

Extra CLI arguments passed to `./start.sh` are appended to `tensorfold-native serve` after the defaults.

---

## Layout & Licence

- [`start.sh`](start.sh) / [`stop.sh`](stop.sh) — Container lifecycle, pre-flight checks, smoke test, and graceful shutdown
- [`scripts/`](scripts/) — [`config.sh`](scripts/config.sh), [`prepare.sh`](scripts/prepare.sh), [`fetch.sh`](scripts/fetch.sh), [`banner.sh`](scripts/banner.sh)
- [`patches/`](patches/) — `0001`–`0007` bit-exact upstream patches, `0008`–`0013` FITQ / `--kv-cache int8` / zero-shadow-cache prefill / `sm_80` decode optimizations, and `0014`–`0019` `TOK=16` MoE / `B=16` DFlash2 / `loop_round` CUDA graphs + mixed-code `attn_multi` / bit-exact fused `router_topk_selfplan_t16`
- **Licence:** Apache License 2.0 (`Copyright 2026 Morrowmake`, see [`LICENSE`](LICENSE)).
