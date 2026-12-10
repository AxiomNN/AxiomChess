#include "neural_backend.hpp"
#include "movegen.hpp"
#include "pb_loader.hpp"
#include "tactical.hpp"
#ifdef AXIOM_USE_NATIVE_CUDA
#include "cuda_pb_backend.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <mutex>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#ifdef AXIOM_USE_ONNXRUNTIME
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <onnxruntime_cxx_api.h>
#ifdef AXIOM_USE_DIRECTML
#include <dml_provider_factory.h>
#endif
#endif

namespace axiom {

namespace {

// Light PSQT bonus for center control and piece development in fallback mode
constexpr int CenterBonus[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  5,  5,  5,  5,  5,  5,  0,
     0,  5, 15, 20, 20, 15,  5,  0,
     0,  5, 20, 30, 30, 20,  5,  0,
     0,  5, 20, 30, 30, 20,  5,  0,
     0,  5, 15, 20, 20, 15,  5,  0,
     0,  5,  5,  5,  5,  5,  5,  0,
     0,  0,  0,  0,  0,  0,  0,  0
};

int infer_onnx_input_format(const std::string& path, int fallbackFmt) {
    if (fallbackFmt > 1) return fallbackFmt;
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    if (lower.find("bt2") != std::string::npos || lower.find("bt3") != std::string::npos ||
        lower.find("bt4") != std::string::npos || lower.find("t82") != std::string::npos ||
        lower.find("t81") != std::string::npos || lower.find("canon") != std::string::npos) {
        return 5;
    }
    return fallbackFmt;
}

#ifdef _WIN32
bool run_process_silent(const std::wstring& exe,
                        const std::vector<std::wstring>& args) {
    std::wstring cmd = L"\"" + exe + L"\"";
    for (const auto& a : args) {
        cmd += L" \"";
        for (wchar_t c : a) {
            if (c == L'"') cmd += L"\\\"";
            else cmd += c;
        }
        cmd += L'"';
    }

    std::vector<wchar_t> buf(cmd.begin(), cmd.end());
    buf.push_back(L'\0');

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};

    BOOL ok = CreateProcessW(
        exe.c_str(),
        buf.data(),
        nullptr,
        nullptr,
        FALSE,
        CREATE_NO_WINDOW,
        nullptr,
        nullptr,
        &si,
        &pi
    );
    if (!ok) return false;

    WaitForSingleObject(pi.hProcess, INFINITE);

    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return code == 0;
}
#endif

} // namespace

bool HeuristicNeuralBackend::load_weights(const std::string& path) {
    if (path.empty()) return true;
    return std::filesystem::exists(path);
}

void HeuristicNeuralBackend::evaluate_batch(const std::vector<Lc0InputTensor>& /*inputs*/,
                                            const std::vector<const Position*>& positions,
                                            std::vector<NNOutput>& outputs) {
    outputs.resize(positions.size());

    for (size_t i = 0; i < positions.size(); ++i) {
        const Position& pos = *positions[i];
        NNOutput& out = outputs[i];
        out.policy.fill(-10.0f);

        int cp = tactical_static_eval(pos);
        // Add light center control bonus
        Color us = pos.side_to_move();
        for (PieceType pt = PAWN; pt <= QUEEN; pt = PieceType(pt + 1)) {
            Bitboard bbUs = pos.pieces(us, pt);
            while (bbUs) cp += CenterBonus[pop_lsb(bbUs)] / 2;
            Bitboard bbTh = pos.pieces(~us, pt);
            while (bbTh) cp -= CenterBonus[pop_lsb(bbTh)] / 2;
        }

        // Map centipawns to [-1, +1] using LC0-style tanh scaling
        out.value = std::tanh(static_cast<float>(cp) / 400.0f);

        MoveList list;
        generate_moves(pos, list, LEGAL);
        for (Move m : list) {
            int pIdx = Lc0Encoder::move_to_policy_index(m, us, {});
            if (pIdx < 0) continue;

            float logit = 0.0f;
            if (pos.is_capture(m)) {
                logit += 1.5f + static_cast<float>(mvv_lva_score(pos, m)) / 2000.0f;
            }
            if (pos.gives_check(m)) {
                logit += 1.0f;
            }
            logit += static_cast<float>(CenterBonus[m.to_sq()]) / 40.0f;
            if (m.type_of() == PROMOTION) {
                logit += (m.promotion_type() == QUEEN) ? 3.0f : 0.5f;
            }
            out.policy[pIdx] = logit;
        }
    }
}

#ifdef AXIOM_USE_ONNXRUNTIME
class OnnxNeuralBackend final : public INeuralBackend {
public:
    explicit OnnxNeuralBackend(std::string backendPref = "auto", int inputFormat = 1)
        : env_(ORT_LOGGING_LEVEL_WARNING, "AxiomChess"),
          backendPref_(std::move(backendPref)),
          inputFormat_(inputFormat) {}

    int required_input_format() const override { return inputFormat_; }

    bool load_weights(const std::string& path) override {
        if (!std::filesystem::exists(path)) return false;
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        if (backendPref_ == "cuda") {
            opts.SetIntraOpNumThreads(1);
            try {
                OrtCUDAProviderOptions cudaOpts{};
                cudaOpts.device_id = 0;
                opts.AppendExecutionProvider_CUDA(cudaOpts);
                activeProvider_ = "ONNX-CUDA";
            } catch (const Ort::Exception& e) {
                std::cerr << "info string CUDA backend unavailable (" << e.what()
                          << "), falling back to CPU\n";
                opts.SetIntraOpNumThreads(0);
                activeProvider_ = "ONNX-CPU";
            }
        } else if (backendPref_ == "auto" || backendPref_ == "directml") {
#ifdef AXIOM_USE_DIRECTML
            try {
                opts.SetIntraOpNumThreads(1);
                opts.DisableMemPattern();
                opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
                Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(opts, 0));
                activeProvider_ = "ONNX-DirectML";
            } catch (const Ort::Exception& e) {
                if (backendPref_ == "directml") {
                    std::cerr << "info string DirectML backend unavailable (" << e.what()
                              << "), falling back to CPU\n";
                }
                opts.SetIntraOpNumThreads(0);
                activeProvider_ = "ONNX-CPU";
            }
#else
            opts.SetIntraOpNumThreads(0);
            activeProvider_ = "ONNX-CPU";
#endif
        } else {
            opts.SetIntraOpNumThreads(0);
            activeProvider_ = "ONNX-CPU";
        }

        try {
#ifdef _WIN32
            std::wstring wpath(path.begin(), path.end());
            session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), opts);
#else
            session_ = std::make_unique<Ort::Session>(env_, path.c_str(), opts);
#endif
        } catch (const Ort::Exception& e) {
            std::cerr << "info string Failed to initialize " << activeProvider_
                      << " session (" << e.what() << "), falling back to CPU\n";
            Ort::SessionOptions cpuOpts;
            cpuOpts.SetIntraOpNumThreads(0);
            cpuOpts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            activeProvider_ = "ONNX-CPU";
#ifdef _WIN32
            std::wstring wpath(path.begin(), path.end());
            session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), cpuOpts);
#else
            session_ = std::make_unique<Ort::Session>(env_, path.c_str(), cpuOpts);
#endif
        }
        std::cout << "info string Loaded ONNX weights (" << activeProvider_ << "): " << path << std::endl;
        return true;
    }

    std::string backend_name() const override { return activeProvider_; }

    void evaluate_batch(const std::vector<Lc0InputTensor>& inputs,
                        const std::vector<const Position*>& /*positions*/,
                        std::vector<NNOutput>& outputs) override {
        const size_t batch = inputs.size();
        outputs.resize(batch);
        if (!session_ || batch == 0) return;

        std::vector<float> flatInput(batch * LC0_INPUT_SIZE);
        for (size_t i = 0; i < batch; ++i) {
            std::copy(inputs[i].begin(), inputs[i].end(), flatInput.begin() + i * LC0_INPUT_SIZE);
        }

        std::array<int64_t, 4> inputShape = { static_cast<int64_t>(batch), LC0_INPUT_PLANES, 8, 8 };
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto inType = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();
        std::vector<Ort::Float16_t> flatInputF16;
        Ort::Value inputTensor{nullptr};
        if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            flatInputF16.resize(flatInput.size());
            for (size_t i = 0; i < flatInput.size(); ++i) {
                flatInputF16[i] = Ort::Float16_t(flatInput[i]);
            }
            inputTensor = Ort::Value::CreateTensor<Ort::Float16_t>(
                memInfo, flatInputF16.data(), flatInputF16.size(), inputShape.data(), inputShape.size());
        } else {
            inputTensor = Ort::Value::CreateTensor<float>(
                memInfo, flatInput.data(), flatInput.size(), inputShape.data(), inputShape.size());
        }

        Ort::AllocatorWithDefaultOptions allocator;
        auto inName = session_->GetInputNameAllocated(0, allocator);
        size_t numOutputs = session_->GetOutputCount();
        std::vector<Ort::AllocatedStringPtr> outNamePtrs;
        std::vector<const char*> outNames;
        int policyOutIdx = -1;
        int valueOutIdx = -1;

        for (size_t o = 0; o < numOutputs; ++o) {
            outNamePtrs.push_back(session_->GetOutputNameAllocated(o, allocator));
            const char* name = outNamePtrs.back().get();
            outNames.push_back(name);
            std::string sname(name);
            if (sname.find("policy") != std::string::npos) policyOutIdx = static_cast<int>(o);
            else if (sname.find("wdl") != std::string::npos || sname.find("value") != std::string::npos) valueOutIdx = static_cast<int>(o);
        }
        if (policyOutIdx < 0) policyOutIdx = 0;
        if (valueOutIdx < 0) valueOutIdx = (numOutputs > 1) ? 1 : 0;

        const char* inNames[] = { inName.get() };
        std::vector<Ort::Value> result;
        {
            std::lock_guard<std::mutex> lock(runMutex_);
            result = session_->Run(Ort::RunOptions{nullptr}, inNames, &inputTensor, 1, outNames.data(), outNames.size());
        }
        auto polType = result[policyOutIdx].GetTensorTypeAndShapeInfo().GetElementType();
        auto valType = result[valueOutIdx].GetTensorTypeAndShapeInfo().GetElementType();
        const float* policyPtrF32 = (polType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) ? nullptr : result[policyOutIdx].GetTensorData<float>();
        const Ort::Float16_t* policyPtrF16 = (polType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) ? result[policyOutIdx].GetTensorData<Ort::Float16_t>() : nullptr;
        const float* valuePtrF32 = (valType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) ? nullptr : result[valueOutIdx].GetTensorData<float>();
        const Ort::Float16_t* valuePtrF16 = (valType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) ? result[valueOutIdx].GetTensorData<Ort::Float16_t>() : nullptr;

        auto valShape = result[valueOutIdx].GetTensorTypeAndShapeInfo().GetShape();
        size_t valStride = (valShape.size() >= 2) ? static_cast<size_t>(valShape[1]) : 1;

        auto getVal = [&](size_t idx) -> float {
            return valuePtrF16 ? valuePtrF16[idx].ToFloat() : valuePtrF32[idx];
        };

        for (size_t i = 0; i < batch; ++i) {
            if (policyPtrF16) {
                for (size_t p = 0; p < LC0_POLICY_SIZE; ++p) {
                    outputs[i].policy[p] = policyPtrF16[i * LC0_POLICY_SIZE + p].ToFloat();
                }
            } else {
                std::copy_n(policyPtrF32 + i * LC0_POLICY_SIZE, LC0_POLICY_SIZE, outputs[i].policy.begin());
            }
            if (valStride >= 3) {
                float w = getVal(i * valStride + 0);
                float d = getVal(i * valStride + 1);
                float l = getVal(i * valStride + 2);
                float sum = w + d + l;
                if (std::abs(sum - 1.0f) > 0.05f) {
                    float m = std::max({ w, d, l });
                    float ew = std::exp(w - m), ed = std::exp(d - m), el = std::exp(l - m);
                    float es = ew + ed + el;
                    w = ew / es;
                    l = el / es;
                }
                outputs[i].value = std::clamp(w - l, -1.0f, 1.0f);
            } else {
                outputs[i].value = std::clamp(getVal(i * valStride), -1.0f, 1.0f);
            }
        }
    }

private:
    Ort::Env env_;
    std::string backendPref_{"cuda"};
    int inputFormat_{1};
    std::string activeProvider_{"ONNX-CPU"};
    std::unique_ptr<Ort::Session> session_;
    std::mutex runMutex_;
};
#endif

std::unique_ptr<INeuralBackend> create_neural_backend(const std::string& weightsPath,
                                                      const std::string& backendPref) {
    if (!weightsPath.empty() && backendPref != "heuristic") {
        bool isOnnx = weightsPath.size() >= 5 &&
                      weightsPath.substr(weightsPath.size() - 5) == ".onnx";
        if (!isOnnx) {
            PbNet net;
            std::string err;
            if (load_lc0_pb(weightsPath, net, err)) {
#ifdef AXIOM_USE_NATIVE_CUDA
                if (backendPref == "cuda" || backendPref == "auto") {
                    if (auto cudaPb = create_cuda_pb_backend(weightsPath, net)) {
                        return cudaPb;
                    }
                }
#endif
                std::cout << "info string Native PB (" << net.blocks << "x" << net.filters
                          << ", nf=" << net.networkFormat << ", pf=" << net.policyFormat
                          << ", in=" << net.inputFormat << "), routing to ONNX GPU backend" << std::endl;
#ifdef AXIOM_AUTO_CONVERT_ONNX
#ifdef AXIOM_USE_ONNXRUNTIME
                std::filesystem::path srcPath(weightsPath);
                std::filesystem::path exeDir;
#ifdef _WIN32
                char exeBuf[MAX_PATH]{};
                if (GetModuleFileNameA(nullptr, exeBuf, MAX_PATH) > 0) {
                    exeDir = std::filesystem::path(exeBuf).parent_path();
                }
#endif
                std::filesystem::path cacheDir = srcPath.parent_path() / "onnx_cache";
                std::error_code ec;
                std::filesystem::create_directories(cacheDir, ec);
                std::string cachedOnnx = (cacheDir / (srcPath.filename().string() + ".onnx")).string();

                std::string lc0Exe;
                std::vector<std::filesystem::path> lc0Candidates;
                if (!exeDir.empty()) lc0Candidates.push_back(exeDir / "lc0.exe");
                lc0Candidates.push_back("lc0.exe");
                lc0Candidates.push_back("build/Release/lc0.exe");
                lc0Candidates.push_back("third_party/lc0/lc0.exe");
                lc0Candidates.push_back("../../third_party/lc0/lc0.exe");
                for (const auto& cand : lc0Candidates) {
                    if (std::filesystem::exists(cand, ec)) {
                        lc0Exe = cand.string();
                        break;
                    }
                }

                if (!std::filesystem::exists(cachedOnnx, ec) && !lc0Exe.empty()) {
                    std::cout << "info string Converting PB/PB.GZ to cached ONNX: " << cachedOnnx << std::endl;
#ifdef _WIN32
                    const std::wstring wLc0 = std::filesystem::path(lc0Exe).wstring();
                    const std::wstring wIn = std::filesystem::path(weightsPath).wstring();
                    const std::wstring wOut = std::filesystem::path(cachedOnnx).wstring();
                    if (!run_process_silent(wLc0,
                                            { L"leela2onnx",
                                              L"--input=" + wIn,
                                              L"--output=" + wOut })) {
                        std::cerr << "info string lc0 leela2onnx conversion failed\n";
                    }
#else
                    std::cerr << "info string Automatic PB->ONNX conversion is Windows-only\n";
#endif
                }
                if (std::filesystem::exists(cachedOnnx, ec)) {
                    const int fmt = infer_onnx_input_format(weightsPath, net.inputFormat);
                    auto onnx = std::make_unique<OnnxNeuralBackend>(backendPref, fmt);
                    if (onnx->load_weights(cachedOnnx)) {
                        return onnx;
                    }
                }
#endif
#endif
            } else {
                std::cerr << "info string Failed to parse PB/PB.GZ (" << err << ")\n";
            }
        } else {
#ifdef AXIOM_USE_ONNXRUNTIME
            const int fmt = infer_onnx_input_format(weightsPath, 1);
            auto onnx = std::make_unique<OnnxNeuralBackend>(backendPref, fmt);
            if (onnx->load_weights(weightsPath)) {
                return onnx;
            }
#endif
        }
    }
    auto fb = std::make_unique<HeuristicNeuralBackend>();
    fb->load_weights(weightsPath);
    return fb;
}

} // namespace axiom
