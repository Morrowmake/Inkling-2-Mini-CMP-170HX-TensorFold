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
1. Build `tensorfold-fitq:420bd93-sm80` from pinned upstream TensorFold (`420bd93fbec9b019e5c3b3f3b317e9169892e963`) + `patches/0001`–`0014` using pinned Zig `0.17.0` and `libtfgrammar.so` (`xgrammar v0.2.8`).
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

---

## Optional: Target-PHOTON Compact INT8 KV (`TARGET_PHOTON`)

For higher concurrent long-context capacity on a single `64 GB` card without modifying any base `FITQ 4.70 bpw` weights, this recipe includes an opt-in **Target-PHOTON** INT8 KV compression runtime (`patches/0014-inkling2-target-photon.patch`, inspired by [PHOTON, `arXiv:2512.20687`](https://arxiv.org/abs/2512.20687)).

When `TARGET_PHOTON=off` *(default)*, zero extra files are downloaded or mounted and runtime behavior is unchanged. Enabling `TARGET_PHOTON=lossless` or `TARGET_PHOTON=balanced` loads a single **`6.13 MiB`** distilled `C=8` neural chunk-pooler sidecar (`inkling2_mini_target_photon_c8.tpkv`, `w_loc=1024`, `sink=64`) and selects the compressed global-visit profile via `TF_INKLING2_TARGET_PHOTON_PROFILE`:

```bash
# Lossless tier: 12 x 256K (+50%) or 3 x 1M on 1x 64 GB CMP 170HX
TARGET_PHOTON=lossless PARALLEL=12 ./start.sh restart
TARGET_PHOTON=lossless CONTEXT=1048576 PARALLEL=3 ./start.sh restart

# High-density balanced tier: 15 x 256K (+88%) or 4 x 1M on 1x 64 GB CMP 170HX
TARGET_PHOTON=balanced PARALLEL=15 ./start.sh restart
TARGET_PHOTON=balanced CONTEXT=1048576 PARALLEL=4 ./start.sh restart
```

### Verified `64 GB` CMP 170HX Trade-Offs (DFlash2 + CUDA Graphs + Prefix Cache)

| `TARGET_PHOTON` | Compressed Global Visits (`C=8`) | Stream @ `256K` | Max `256K` (64 GB) | Max `1M` (64 GB) | Peak Agg Decode (`37K`/stream) | `240K` Prefill TTFT | Short `equiv` (`<= 1,024` tok) | `248K` Shared-Prefix Gate (`short`, `tool`, `s200k`, `multi`, `qa64k`) |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`off` *(default)*** | `0 / 8` | `4,667 MiB` | `8` (`55.4 GiB`) | `1–2`* | `293.4 tok/s` (`C=8`) | `50.95 s` | `24 / 24` | `31 / 31` (`100.0%`) |
| **`lossless`** | `3 / 8` (`0x2a`: `g1, g3, g5`) | **`3,327 MiB`** (`1.40×`) | **`12`** (`+50%`) | **`3`** | **`552.3 tok/s`** (`1.88×`, `C=12`) | **`42.94 s`** (`-15.7%`) | **`24 / 24`** *(bit-exact)* | **`31 / 31` (`100.0%`)** + live **`915K`** needle PASS |
| **`balanced`** | `4 / 8` (`0x6c`: `g2, g3, g5, g6`) | **`2,880 MiB`** (`1.62×`) | **`15`** (`+88%`) | **`3–4`* | **`617.2 tok/s`** (`2.10×`, `C=15`) | **`43.98 s`** (`-13.7%`) | **`24 / 24`** *(bit-exact)* | `29 / 31` (`93.5%`; `10/10` multi-needle, `11/12` s200k, `2/3` qa64k, `2/2` tool) + live **`915K`** needle PASS (`101.4 tok/s`) |

- **Direct engine env vars:** `TF_INKLING2_TARGET_PHOTON=<path.tpkv>` and `TF_INKLING2_TARGET_PHOTON_PROFILE=lossless|balanced|all8|file` (requires `--kv-cache int8`; unset profile reads the `.tpkv` header mask, which defaults to `lossless` on the unified `c8` sidecar; runtime supports chunk sizes `C <= 16`).
- **Kernel & trade-offs:** Patch `0014` includes a 0-spill BF16 Tensor-Core 2-stage `cp.async` split-K verify kernel (`target_photon_splitk.cuh`) that shares every coarse & local INT8 KV tile read across all 8 DFlash2 verify rows (`+24%` to `+86%` faster than scalar per-row decode). With it, `lossless` matches or beats stock on single-stream DFlash2 decode (`182.1 tok/s` at `128K`, `180.7 tok/s` at `192K` = `+12.7%` vs stock) and beats stock at every concurrency (`C=4`: `+12.4%`, `C=8`: `+5.9%`, `C=12`: `1.88×`) while delivering `-15.7%` lower `240K` TTFT. (*`1M` max streams with DFlash2 on `64 GB`: `1` off, `3` lossless/balanced; `2` off / `4` balanced without DFlash2 or with `TF_INKLING2_PROMPT_ROWS=1024`.)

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
| `TARGET_PHOTON` | `off` | Optional Target-PHOTON compact INT8 KV sidecar profile (`off`, `lossless`, or `balanced`; requires `KV_DTYPE=int8`) |
| `DRAFTS` | `1` | `1` enables DFlash2 (`--drafter`), `0` passes `--no-drafts` |
| `THINKING` / `REASONING_EFFORT` | `1` / *(unset)* | Thinking mode toggle and effort override |
| `VISION` / `VISION_URLS` | `0` / `0` | Enable vision tower (`--vision`, `--vision-urls`) |
| `PROMPT_CACHE_GIB` | *(auto)* | Cap GPU prompt cache size in GiB |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `1` | VRAM reserve in GiB |
| `TENSORFOLD_API_KEY` | *(unset)* | Optional bearer token for the API (passed into container by name only) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for `scripts/fetch.sh` |
| `MODEL_DIR` / `DRAFTER_DIR` / `TARGET_PHOTON_DIR` | `$HOME/models/hf/...` | Local checkpoint and optional Target-PHOTON sidecar directories |

Extra CLI arguments passed to `./start.sh` are appended to `tensorfold-native serve` after the defaults.

---

## Layout & Licence

- [`start.sh`](start.sh) / [`stop.sh`](stop.sh) — Container lifecycle, pre-flight checks, smoke test, and graceful shutdown
- [`scripts/`](scripts/) — [`config.sh`](scripts/config.sh), [`prepare.sh`](scripts/prepare.sh), [`fetch.sh`](scripts/fetch.sh), [`banner.sh`](scripts/banner.sh)
- [`patches/`](patches/) — `0001`–`0007` bit-exact upstream patches + `0008`–`0014` FITQ, `--kv-cache int8`, gated kernel, zero-shadow-cache prefill, and `sm_80` decode optimization patches (`rowdot_warp`, `dec_q16w8`, parallel `gate_down_tc16`, and opt-in Target-PHOTON compact INT8 KV)
- **Licence:** Apache License 2.0 (`Copyright 2026 Morrowmake`, see [`LICENSE`](LICENSE)).
