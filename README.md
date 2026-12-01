# AxiomChess

**Author:** Axiom Team  
**License:** GNU General Public License v3.0 (GPL-3.0)

AxiomChess is a hybrid UCI chess engine written in **C++20** and **CUDA**, built around **Leela Chess Zero (LC0)** neural network architectures and MCTS search, enhanced with selective tactical search modules to eliminate short- and medium-horizon tactical blindness while preserving deep neural strategic understanding.

![AxiomChess Search Architecture](assets/axiomchess_search_architecture.svg)

---

## What Makes AxiomChess Unique (vs. LC0)

While AxiomChess shares LC0's neural network ecosystem and PUCT/MCTS foundations, it introduces **three selectable search modes** (`SearchMode` UCI option) and a custom dual-GPU inference pipeline:

1. **`mcts` — Pure LC0-Style MCTS**
   - Pure neural MCTS with FPU reduction, dynamic logarithmic `cpuct(N)`, `PolicySoftmaxTemp`, Lower Confidence Bound (LCB) root selection, mate-distance preference, collision-tolerant batching, and double-buffered CPU/GPU overlap.
2. **`mcts_extended` — Adversarial Tactic Calculus (ATC)**
   - Combines neural MCTS with:
     - **6-ply Multi-Ply Root Tactical Prover** (`tactical_quiescence`) over captures, checks, promotions, tempo threats, and top NN candidate moves to catch forced mates and tactical blunders at the root.
     - **Entropy-Gated Leaf ATC (`apply_atc`)**: refines leaf priors and values only when clear tactical evidence exists (`replyConf >= 0.30`), preserving positional sacrifices judged sound by the neural network.
3. **`hybrid_mcts` — Neural MCTS + Parallel Alpha-Beta `RootProof`**
   - Pairs neural MCTS with a parallel **Iterative-Deepening Alpha-Beta `RootProof`** search (up to depth 8–12, CPU or batched NN leaf evaluation) to uncover deep combinations and attacking sacrifices.
   - Evaluates non-quiet MCTS leaves with `tactical_quiescence` for mate detection and confidence-gated value blending (`HybridQWeight`) on a **single GPU forward pass**, with visit-decaying `proofQBonus` so MCTS retains final strategic authority.
4. **Custom Dual GPU Pipeline**
   - **Native CUDA FP16 Backend** (`cublasGemmEx`, pinned host memory, async CUDA streams, and **CUDA Graphs** per batch size) with zero external runtime dependencies for Classical ResNets, SE-ResNets (ReLU/Mish), and **T79 Attention Policy Heads** (`SELU` embedding + scaled dot-product attention).
   - **ONNX Runtime CUDA Auto-Routing**: automatically converts non-native `.pb`/`.pb.gz` networks (T60/T70/T75, T80/T82, **BT2/BT3/BT4** Transformers) via `lc0 leela2onnx` (cached on disk) and runs them on **ONNX-CUDA** (FP32 and FP16).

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
  - **`lc0.exe`** *(optional)*: if present alongside `AxiomChess.exe`, non-native `.pb`/`.pb.gz` networks are automatically converted to cached `.onnx` via `lc0 leela2onnx`.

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

### `mcts_extended` — Balanced Hybrid Preset (Recommended)
Combines strong NN positional judgment (`Atc_KappaMax=7`) with sharp tactical exploration (`Atc_AlphaPolicy=32`, `Atc_ClipLogit=190`) and the 6-ply root tactical prover:
```ini
SearchMode=mcts_extended
Hash=128
Threads=2
Atc_MaxReplies=8
Atc_AlphaPolicy=32
Atc_BetaCp=55
Atc_TauSigCp=95
Atc_ClipLogit=190
Atc_HeatScaleCp=300
Atc_KappaMax=7
Atc_TauOrCp=155
```
- **NN-Centric / Strategic variant**: `Atc_MaxReplies=6`, `Atc_AlphaPolicy=20`, `Atc_BetaCp=75`, `Atc_TauSigCp=120`, `Atc_ClipLogit=140`, `Atc_HeatScaleCp=380`, `Atc_KappaMax=5`, `Atc_TauOrCp=170`.
- **Tactical Aggressive variant**: `Atc_MaxReplies=10`, `Atc_AlphaPolicy=45`, `Atc_BetaCp=40`, `Atc_TauSigCp=80`, `Atc_ClipLogit=240`, `Atc_HeatScaleCp=220`, `Atc_KappaMax=22`, `Atc_TauOrCp=100`.

### `hybrid_mcts` — Recommended Preset
Pairs neural MCTS with Iterative-Deepening Alpha-Beta `RootProof` (`RootProofNnEval=off` reaches depth 5–8 quickly in blitz/rapid; set `RootProofNnEval=on` for long time controls `10m+`):
```ini
SearchMode=hybrid_mcts
Hash=128
Threads=2
MoveOverhead=50
HybridQWeight=18
Atc_HeatScaleCp=300
RootProof=on
RootProofThreads=4
RootProofNnEval=off
RootProofDepth=8
RootProofCandidates=16
RootProofMs=500
RootAttackPrior=10
RootProofWeight=20
RootProofQBonus=80
RootProofPseudoVisits=12
RootProofFloor=400
```

---

## Credits & Acknowledgements

- **[Leela Chess Zero (LC0)](https://lczero.org/)**: AxiomChess relies on LC0's neural network weights format (`net.proto`), 112-plane board representation, canonical 1858 policy mapping, MCTS/PUCT design principles, and `lc0 leela2onnx` conversion tooling.
- **[Fathom](https://github.com/jdart1/Fathom)** (MIT License): Syzygy tablebase probing library.
- **[miniz](https://github.com/richgel999/miniz)** (MIT License): DEFLATE/gzip decompression for `.pb.gz` weights.
- **nnue-probe** / **ONNX Runtime** / **NVIDIA CUDA**: Supporting inference and evaluation libraries.

---

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — the same license used by Leela Chess Zero. See [LICENSE](LICENSE) for details.
