# AxiomChess

**Author:** Axiom Team  
**License:** GNU General Public License v3.0 (GPL-3.0)

AxiomChess is a hybrid UCI chess engine written in **C++20** and **CUDA**, built around **Leela Chess Zero (LC0)** neural network architectures and MCTS search, enhanced with selective tactical search modules to eliminate short- and medium-horizon tactical blindness while preserving deep neural strategic understanding.

![AxiomChess Search Architecture](assets/axiomchess_search_architecture.svg)

---

## What Makes AxiomChess Unique (vs. LC0)

While AxiomChess shares LC0's neural network ecosystem and PUCT/MCTS foundations, it introduces **three selectable search modes** (`SearchMode` UCI option) and a custom dual-GPU inference pipeline:

1. **`mcts` — Pure LC0-Style MCTS**
   - Uses the isolated LC0-pure selection policy: neural MCTS with FPU reduction, dynamic logarithmic `cpuct(N)`, `PolicySoftmaxTemp`, Lower Confidence Bound (LCB) root selection, mate-distance preference, collision-tolerant batching, and double-buffered CPU/GPU overlap.
2. **`mcts_extended` — Adversarial Tactic Calculus (ATC)**
   - Uses the isolated LC0-pure selection policy plus ATC corrections:
     - **6-ply Multi-Ply Root Tactical Prover** (`tactical_quiescence`) over captures, checks, promotions, tempo threats, and top NN candidate moves to catch forced mates and tactical blunders at the root.
     - **Entropy-Gated Leaf ATC (`apply_atc`)**: refines leaf priors and values only when clear tactical evidence exists (`replyConf >= 0.30`), preserving positional sacrifices judged sound by the neural network.
3. **`hybrid_mcts` — Neural MCTS + Parallel Alpha-Beta `RootProof`**
   - Shares the same LC0-pure PUCT selection/pipelining base (FPU, dynamic `cpuct(N)`, LCB, collision-tolerant batching) and pairs it with a parallel **Iterative-Deepening Alpha-Beta `RootProof`** search (up to depth 8–12, CPU or batched NN leaf evaluation) to uncover deep combinations and attacking sacrifices.
   - Evaluates non-quiet MCTS leaves with `tactical_quiescence` for mate detection and confidence-gated value blending (`HybridQWeight`) on a **single GPU forward pass**, with persistent `proofQBonus` for proven mates; advisory non-mate proof evidence is folded into LCB/tie-break scores and into the reported `score cp`.
4. **Custom Dual GPU Pipeline**
   - **Native CUDA FP16 Backend** (`cublasGemmEx`, pinned host memory, async CUDA streams, and **CUDA Graphs** per batch size) with zero external runtime dependencies for Classical ResNets, SE-ResNets (ReLU/Mish), and **T79 Attention Policy Heads** (`SELU` embedding + scaled dot-product attention).
   - **ONNX Runtime CUDA Auto-Routing**: automatically converts non-native `.pb`/`.pb.gz` networks (T60/T70/T75, T80/T82, **BT2/BT3/BT4** Transformers) via `lc0 leela2onnx` (cached on disk) and runs them on **ONNX-CUDA** (FP32 and FP16). With `InputFormat=auto`, `.pb`/`.pb.gz` uses the protobuf header format and `.onnx` defaults to `1` (set `InputFormat=5` explicitly for canonical T82/BT3 `.onnx` models; the active `InputFormat` is always printed in `info string` at load time).

---

## What Is Shared with LC0

- **Network Formats & Input Encoding**: Full 112-plane LC0 encoding (`InputFormat` 1–5: `INPUT_CLASSICAL_112_PLANE`, `INPUT_112_WITH_CASTLING_PLANE`, and `INPUT_112_WITH_CANONICALIZATION` / `V2` with horizontal mirroring and `HistoryFill = fen_only`), canonical 1858-move policy indexing, and direct `.pb` / `.pb.gz` protobuf weight loading.
- **Core MCTS Mechanics**: PUCT with FPU reduction, logarithmic `cpuct(N)`, LCB root selection, Tree Reuse across moves, and 2-fold repetition draw handling.
- **Syzygy Tablebases**: 3–7 piece endgame probing (DTZ at root, thread-safe WDL at leaves) via **Fathom**, with automatic safe fallback to normal search when no tablebases are found.

---

## Building (Windows / MSVC + CUDA)

### Prerequisites
- CMake 3.20+
- Visual Studio 2022 (MSVC C++20 + C11 atomics)
- NVIDIA CUDA Toolkit (tested with v12.5)
- *(Optional, for Transformer/BT4 `.onnx` nets)* ONNX Runtime GPU SDK in `third_party/onnxruntime_gpu_cu12`

### Runtime Dependencies (Not Bundled)
Like LC0, AxiomChess does **not** bundle heavy GPU runtime libraries in this repository. Place the required DLLs in the same directory as `AxiomChess.exe` (or in your system `PATH`):
- **Native CUDA FP16 Backend** (Classical, SE-ResNet, T79):
  - NVIDIA CUDA 12 runtime & cuBLAS (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll` — provided by the NVIDIA CUDA Toolkit 12.x).
- **ONNX-CUDA Backend** *(optional, for T60/T70/T80/T82 and BT2/BT3/BT4 nets)*:
  - **ONNX Runtime GPU (CUDA 12)**: `onnxruntime.dll`, `onnxruntime_providers_cuda.dll`, `onnxruntime_providers_shared.dll` (from the official Microsoft ONNX Runtime GPU release).
  - **NVIDIA cuDNN 9.x**: `cudnn64_9.dll` and companion `cudnn_*.dll` libraries required by ONNX Runtime's CUDA provider.
  - **`lc0.exe`** *(optional)*: if present alongside `AxiomChess.exe`, non-native `.pb`/`.pb.gz` networks are automatically converted to cached `.onnx` via `CreateProcessW` (`lc0 leela2onnx`, no shell/command-line `std::system`).

### Build Steps
```powershell
cmake -S . -B build
cmake --build build --config Release
```

### Running Tests
```powershell
.\build\Release\perft_test.exe
.\build\Release\tactical_test.exe
.\build\Release\mcts_test.exe
```

---

## Main UCI Options

| Option | Description |
| --- | --- |
| `SearchMode` | `hybrid_mcts` (default), `mcts`, or `mcts_extended` |
| `WeightsFile` | Path to LC0 `.pb` / `.pb.gz` or `.onnx` weights |
| `Backend` | `cuda` (default), `cpu`, `directml`, or `heuristic` |
| `SyzygyPath` | Path(s) to Syzygy `.rtbw`/`.rtbz` files (`;` separated on Windows) |
| `Hash` | `NNCache` size in MB (recommended `64`–`256`) |
| `Threads` | MCTS worker threads (recommended `2`–`4`) |
| `Atc_*` | Tuning parameters for `mcts_extended` (ATC) |
| `RootProof*`, `HybridQWeight` | Tuning parameters for `hybrid_mcts` |

---

## Recommended UCI Presets

> **Choosing a Network & Mode for Your GPU:**
> - **Mid-range / 4–6 GB GPUs (e.g. RTX 3050 Laptop)** in blitz/rapid: fast distilled or medium networks (e.g. `t1-256x10-distilled`, `15x192`, `20x256`) achieve **1,700–2,200+ NN evals/s** and benefit strongly from `hybrid_mcts` or `mcts_extended`.
> - **Heavy Transformer networks (`768x15x24h-t82`, `BT3-768x15x24h`)**: on 4–6 GB GPUs these run at **~350–450 NPS** via ONNX-CUDA. Pure `SearchMode=mcts` is recommended for maximum tactical accuracy at short time controls; if you use `hybrid_mcts` or `mcts_extended`, use the **Transformer-calibrated presets** below so 1-ply heuristics do not overpower the network's evaluations.

### `mcts_extended` — Transformer Preset (Recommended for `t1`/`t82`/`BT3`)
Light tactical guardrails that preserve the Transformer's policy and value:
```ini
SearchMode=mcts_extended
Hash=128
Threads=2
Atc_MaxReplies=4
Atc_AlphaPolicy=8
Atc_BetaCp=100
Atc_TauSigCp=140
Atc_ClipLogit=60
Atc_HeatScaleCp=500
Atc_KappaMax=3
Atc_TauOrCp=180
```

- **Fast ResNet / Aggressive Tactical variant (for `20x256`, `15x192`, `t1-256x10`)**: `Atc_MaxReplies=8`, `Atc_AlphaPolicy=32`, `Atc_BetaCp=55`, `Atc_TauSigCp=95`, `Atc_ClipLogit=190`, `Atc_HeatScaleCp=300`, `Atc_KappaMax=7`, `Atc_TauOrCp=155`.

### `hybrid_mcts` — Transformer Preset (Long TC / Experimental)
Pairs neural MCTS with a fast, non-intrusive `RootProof` safety check (`100 ms`) and low `HybridQWeight`:
```ini
SearchMode=hybrid_mcts
Hash=128
Threads=2
MoveOverhead=50
HybridQWeight=3
Atc_HeatScaleCp=450
RootProof=on
RootProofThreads=4
RootProofNnEval=off
RootProofDepth=6
RootProofCandidates=8
RootProofMs=100
RootAttackPrior=0
RootProofWeight=3
RootProofQBonus=80
RootProofPseudoVisits=2
RootProofFloor=50
```

- **Fast ResNet / Blitz variant (for `20x256`, `15x192`)**: `HybridQWeight=18`, `Atc_HeatScaleCp=300`, `RootProofDepth=8`, `RootProofCandidates=16`, `RootProofMs=500`, `RootAttackPrior=10`, `RootProofWeight=20`, `RootProofQBonus=80`, `RootProofPseudoVisits=12`, `RootProofFloor=400` (set `RootProofNnEval=on` for long time controls `10m+`).

### Recommended Match Configuration (Blitz / Rapid)
Based on SPRT benchmarks (`t1-256x10-distilled`, `791556`), **`mcts_extended`** is the strongest configuration for blitz and rapid play (`+20 Elo` over pure `mcts`), while `hybrid_mcts` (`RootProof=auto`) is best reserved for long time controls:
```ini
SearchMode=mcts_extended
InputFormat=auto          # set InputFormat=5 explicitly when loading canonical T82/BT3 .onnx nets directly
Hash=256
Threads=1                 # if using Threads>=2, set TreeReuse=off for multi-thread stability
```

> [!IMPORTANT]
> **Using `BT3` / `T82` / `BT2` / `BT4` Networks (`InputFormat`)**:
> - If you load a **`.pb` or `.pb.gz`** file (e.g. `BT3-768x15x24h.pb.gz`), `InputFormat=auto` reads the format (`5`) **automatically** from the protobuf header.
> - If you load a **`.onnx`** file directly (e.g. `BT3-768x15x24h.onnx`), `InputFormat=auto` defaults to **`1`** (classical), because `.onnx` files have no LC0 protobuf header. **You must set `InputFormat=5` explicitly** (check the startup log: `info string Loaded ONNX weights (..., InputFormat=5)`).

---

## Credits & Acknowledgements

- **[Leela Chess Zero (LC0)](https://lczero.org/)**: AxiomChess relies on LC0's neural network weights format (`net.proto`), 112-plane board representation, canonical 1858 policy mapping, MCTS/PUCT design principles, and `lc0 leela2onnx` conversion tooling.
- **[Fathom](https://github.com/jdart1/Fathom)** (MIT License): Syzygy tablebase probing library.
- **[miniz](https://github.com/richgel999/miniz)** (MIT License): DEFLATE/gzip decompression for `.pb.gz` weights.
- **nnue-probe** / **ONNX Runtime** / **NVIDIA CUDA**: Supporting inference and evaluation libraries.

---

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — the same license used by Leela Chess Zero. See [LICENSE](LICENSE) for details.
