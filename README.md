# Local-Ornith-35B-Apple-M4-Engine

[![Made with Passion in Spain](https://img.shields.io/badge/Made%20with%20Passion%20in-Spain%20%F0%9F%87%AA%F0%9F%87%B8-red.svg)](https://github.com/Zar-Manah)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.0.0-brightgreen.svg)](https://github.com/Zar-Manah/Local-Ornith-35B-Apple-M4-Engine/releases/tag/v1.0.0)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M4%20%26%20M5%20(M1--M3%20ready)-black.svg)](#apple-silicon-compatibility-m1-to-m5)

**The world's best engine for running 35B MoE models (`Ornith-1.5-35B-A3B` / `Qwen3.5-MoE`) locally on 16 GB unified-memory Apple Silicon M4 & M5 devices using CPU & direct NVMe SSD streaming — beats `llama.cpp` and `ik_llama.cpp` with zero swap.**

A ~16.5 GB 35B Mixture-of-Experts model (`1.62 GB` hot backbone + `14.91 GB` sparse experts across 256 experts, top-8 routing) cannot fit inside Metal VRAM alongside macOS on a 16 GB Mac (`MLX` and standard GPU `llama.cpp` hit out-of-memory limits or swap thrashing), while stock CPU runners require custom mmap/streaming adaptation to avoid repacking gigabytes into swap. `Local-Ornith-35B-Apple-M4-Engine` solves that directly: it keeps only the active backbone warm in RAM and streams sparse experts directly from the NVMe SSD on demand — giving you fast, stable 35B inference up to `131,072` context on a 16 GB machine.

---

## Verified Benchmarks (`Ornith-1.5-35B-A3B-APEX-I-Compact.gguf`, 8 Threads, 16 GB M4)

Measured head-to-head on identical real multi-turn prompts (`1,519` tokens with XML tool calls, HTML code, and tool responses, `--temp 0`):

| Metric | `ik_llama.cpp` (`q6_0` KV, `-fa on`) | `Local-Ornith-35B-Apple-M4-Engine` | Improvement |
|---|---:|---:|---|
| **Cold Model Load** | `9.41s` | **`0.23s`** | **~40x faster** |
| **Long-Context Prefill (1,519 tok)** | `36.05 t/s` | **`37.27 t/s`** | **Faster prefill** |
| **Token Decode @ 1,519 Context** | `7.97 t/s` | **`11.12 t/s`** | **+39.5% faster** |
| **Greedy Output Parity vs `f16` KV** | Diverged at char 40 in `q6_0` | **100% exact (96/96 tok)** | **Lossless match** |

*(Note: Standard GPU runners such as `MLX` or stock Metal `llama.cpp` cannot run a ~16.5 GB 35B MoE model inside 16 GB unified GPU memory without out-of-memory failures or severe swap thrashing; `ik_llama.cpp` configured with `q6_0` KV is used here as the practical CPU/NVMe-capable comparison baseline.)*

---

## Apple Silicon Compatibility (M1 to M5)

| Chip Family | Support Status | Notes |
|---|---|---|
| **Apple M4** (Base / Pro / Max / Ultra) | **Native Prebuilt Ready** | Target of the release binary; Pro / Max / Ultra scale even higher with more P-cores and memory bandwidth. |
| **Apple M5** (and newer M-series) | **Works Out of the Box (Even Faster)** | Runs the prebuilt ARM64 binary directly with equal efficiency and higher speed from faster CPU, memory, and NVMe throughput. |
| **Apple M1 / M2 / M3** | **Full Architectural Compatibility** | Uses ARM64 NEON `sdot`, Darwin `mmap`, and Apple `Accelerate` (proportionally slower per generation). Replace `-mcpu=apple-m4` with `-mcpu=native` in [`Makefile`](Makefile) before compiling to match M1–M3 instructions cleanly. |

---

## Why It Outperforms Generic Runners on 16 GB

* **Instant `0.23s` Cold Load & Zero Swap:** Streams `14.91 GB` of sparse experts on demand via `MADV_RANDOM` NVMe `mmap` + async I/O prefetching while warming only the `1.62 GB` active backbone (`--pin-hot` optional for `mlock`).
* **Zero Metal VRAM Contention:** Leaves unified GPU memory clean instead of fighting macOS windowing and OS caches on 16 GB devices.
* **Cooler Sustained Thermals on Fanless Apple Silicon:** Unlike Metal/GPU runners that saturate unified GPU cores and memory bandwidth continuously (often heating fanless Apple Silicon systems rapidly even on smaller models), keeping the GPU idle while streaming sparse MoE slices with zero swap avoids sustained GPU power draw and swap-thrashing heat during long sessions *(formal `powermetrics` thermal comparison planned)*.
* **Fast Multi-Turn Agentic Sessions (`KV + DeltaNet Prefix Cache`):** Caches exact token prefixes across user turns and tool calls in both `--chat` and `--server` (OpenAI-compatible HTTP/SSE), preventing full prompt recomputation.
* **Lossless `Q6_0` KV + Self-Test:** Compact Flash-GQA `Q6_0` KV cache matching `f16` greedy outputs bit-for-bit, backed by a built-in `--verify-quant` check.

---

## Quick Start

### Option 1 — Download Prebuilt Binary (`Apple M4 & M5`)

Download [`Local-Ornith-35B-Apple-M4-Engine-v1.0.0-macos-arm64.tar.gz`](https://github.com/Zar-Manah/Local-Ornith-35B-Apple-M4-Engine/releases/tag/v1.0.0) (`~164 KB` compressed archive containing the standalone `~421 KB` binary, `README.md`, and `LICENSE`), extract it, and run the built-in self-test:

```bash
tar -xzf Local-Ornith-35B-Apple-M4-Engine-v1.0.0-macos-arm64.tar.gz
./Local-Ornith-35B-Apple-M4-Engine --verify-quant
```

*(If downloaded through a web browser and macOS Gatekeeper blocks execution, run `xattr -d com.apple.quarantine ./Local-Ornith-35B-Apple-M4-Engine` once.)*

### Option 2 — Build from Source (`Apple M4 / M5`, or M1–M3 with `-mcpu=native`)

Requires macOS ARM64 with Apple Clang (`xcode-select --install`) and macOS `Accelerate`:

```bash
git clone https://github.com/Zar-Manah/Local-Ornith-35B-Apple-M4-Engine.git
cd Local-Ornith-35B-Apple-M4-Engine
# On M1 / M2 / M3 Macs, replace -mcpu=apple-m4 -> -mcpu=native in Makefile first
make -j8
./Local-Ornith-35B-Apple-M4-Engine --verify-quant
```

Expected self-test output:
```text
verify_quant_kernels: PASS
```

### Download & Run a Compatible `qwen35moe` GGUF Model

Download `Ornith-1.5-35B-A3B-APEX-I-Compact.gguf` from Hugging Face ([`mudler/Ornith-1.5-35B-A3B-APEX-GGUF`](https://huggingface.co/mudler/Ornith-1.5-35B-A3B-APEX-GGUF); standard quantizations are also available at [`ornith-ai/Ornith-1.5-35B-A3B-GGUF`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF)), or use any compatible `qwen35moe` GGUF file:

```bash
# Example download into ./models/ via Hugging Face CLI
hf download mudler/Ornith-1.5-35B-A3B-APEX-GGUF Ornith-1.5-35B-A3B-APEX-I-Compact.gguf --local-dir ./models

# Interactive agentic terminal chat (built-in write_file / read_file / bash tools + live prefix cache)
./Local-Ornith-35B-Apple-M4-Engine -m ./models/Ornith-1.5-35B-A3B-APEX-I-Compact.gguf --chat

# OpenAI-compatible HTTP/SSE server on 127.0.0.1:8099
./Local-Ornith-35B-Apple-M4-Engine -m ./models/Ornith-1.5-35B-A3B-APEX-I-Compact.gguf --server --port 8099 --prefetch-threads 2

# Raw prefill & decode micro-benchmark
./Local-Ornith-35B-Apple-M4-Engine -m ./models/Ornith-1.5-35B-A3B-APEX-I-Compact.gguf --bench --pp 256 --tg 32 --prefetch-threads 2
```

*(If `-m` is omitted, the binary automatically looks for `Ornith-1.5-35B-A3B-APEX-I-Compact.gguf` in `./`, `./models/`, and `$HOME/Models/`.)*

---

## Under the Hood: Architecture & CLI Reference

Built as a zero-dependency C++20 engine (`~421 KB`, `ggml`-free, Python-free) tailored for Apple Silicon hybrid execution:

* **Hybrid Compute Kernels:** Dense layers and shared experts run on **Apple `Accelerate` AMX (`cblas_sgemm`)**; sparse `Q3_K` / `Q4_K` / `Q6_K` experts run on **block-outer multi-token ARM NEON `sdot` kernels** with multi-accumulator ILP.
* **NEON Flash-GQA:** Groups all 8 GQA query heads per `Q6_0` KV load, switching automatically to 4-way split Flash-Decoding at longer contexts.
* **Asymmetric Work-Stealing Pool (`M4ThreadPool`):** Dynamic tile scheduling prevents E-core tail stalls across P-core / E-core layouts (`4 P-cores + 6 E-cores` and larger Apple Silicon topologies).

```mermaid
flowchart LR
    A[GGUF Model mmap] -->|Hot 1.62 GB Backbone| B[NEON + Accelerate AMX]
    A -->|Sparse 14.91 GB Experts| C[Async NVMe Prefetcher + MADV_RANDOM]
    B --> D[Gated DeltaNet Linear Layers]
    B --> E[Flash-GQA Q6_0 KV Attention]
    D --> F[256-Expert MoE Router Top-8]
    E --> F
    C --> F
    F -->|Block-Outer SDOT + ILP| G[M4ThreadPool P/E Work-Stealing]
    G --> H[OpenAI HTTP/SSE Server / Agentic Terminal Chat]
```

### CLI Options

* `-m, --model <path>`: Path to GGUF weights file.
* `-t, --threads <N>`: Compute worker threads (default `8`).
* `--prefetch-threads <N>`: Async SSD expert prefetch threads (default `2`, `0` to disable).
* `--pin-hot`: `mlock` the `~1.6 GB` hot backbone weights in RAM.
* `--no-warm`: Skip upfront warm-touch of the hot backbone during load.
* `-c, --ctx <N>`: Maximum context length (default `131072`).
* `-n, --max-tokens <N>`: Maximum generated tokens (`-1` for unlimited).
* `--temp <float>`: Sampling temperature (`0` for greedy, `0.6` default in `--chat`).
* `--chat`: Interactive terminal chat mode with local tools (`--no-tools` / `--no-think` supported).
* `--server --port <N>`: OpenAI `/v1/chat/completions` and `/v1/completions` HTTP/SSE server (`--separate-reasoning`, `--verbose`).
* `--bench`: Micro-benchmark mode (`--pp`, `--tg`).
* `--verify-quant`: Run built-in quantized kernel parity self-test.

---

## Security & Privacy

* **100% Local Execution:** Inference, tokenization, KV caching, and agentic local tools (`write_file`, `read_file`, `bash` — active by default in `--chat`, or disabled via `--no-tools`) execute strictly on your device with zero cloud calls, zero telemetry, and zero outbound network traffic. `--server` binds to `127.0.0.1` by default.
* **Clean Codebase:** Zero hardcoded user paths, credentials, or device identifiers.

---

## Acknowledgements

* **GGUF & Block Quantization Specification:** Built cleanly from scratch (`ggml`-free) implementing the open [GGUF](https://github.com/ggerganov/ggml) container specification and `Q3_K` / `Q4_K` / `Q6_K` / `Q6_0` block layouts designed by Georgi Gerganov and contributors.
* **Model Weights:** [`Ornith-1.5-35B-A3B`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) and community APEX-I quantizations [`mudler/Ornith-1.5-35B-A3B-APEX-GGUF`](https://huggingface.co/mudler/Ornith-1.5-35B-A3B-APEX-GGUF).

---

## License

The `Local-Ornith-35B-Apple-M4-Engine` engine source code and release binaries are distributed under the [MIT License](LICENSE). Model weights (`Ornith-1.5-35B-A3B` and compatible GGUFs) are separate third-party artifacts governed by their respective upstream licenses.  
**Crafted with passion in Spain 🇪🇸 by [Zar-Manah](https://github.com/Zar-Manah).**
