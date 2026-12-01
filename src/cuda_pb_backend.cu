#include "cuda_pb_backend.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <mutex>
#include <vector>

namespace axiom {

namespace {

constexpr int MAX_BATCH = 64;

__device__ __forceinline__ float d_act(float x, int actType) {
    if (actType == 0) return x;
    if (actType == 2) {
        // Mish: x * tanh(ln(1 + exp(x)))
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        return x * tanhf(sp);
    }
    if (actType == 3) {
        // SELU
        constexpr float alpha = 1.6732632423543773f;
        constexpr float scale = 1.0507009873554805f;
        return scale * (x > 0.0f ? x : alpha * (expf(x) - 1.0f));
    }
    return x > 0.0f ? x : 0.0f;
}

// Convert NCHW float32 [B, C, 64] -> NHWC half [B, 64, C]
__global__ void k_nchw_to_nhwc_fp16(const float* __restrict__ in, __half* __restrict__ out, int batch, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * 64 * C;
    if (idx >= total) return;
    int c = idx % C;
    int sq = (idx / C) & 63;
    int b = idx / (C * 64);
    out[idx] = __float2half(in[b * (C * 64) + c * 64 + sq]);
}

// im2col for 3x3 conv on 8x8 NHWC [B, 8, 8, C] -> [B * 64, 9 * C]
__global__ void k_im2col_3x3_nhwc_fp16(const __half* __restrict__ in, __half* __restrict__ col, int batch, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * 64 * 9 * C;
    if (idx >= total) return;

    int c = idx % C;
    int k = (idx / C) % 9;
    int bsq = idx / (9 * C);
    int b = bsq >> 6;
    int sq = bsq & 63;

    int y = sq >> 3;
    int x = sq & 7;
    int ky = (k / 3) - 1;
    int kx = (k % 3) - 1;
    int iy = y + ky;
    int ix = x + kx;

    if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
        int isq = (iy << 3) | ix;
        col[idx] = in[(b * 64 + isq) * C + c];
    } else {
        col[idx] = __float2half(0.0f);
    }
}

// Add bias + optional residual + activation in-place on [B * 64, C]
__global__ void k_bias_res_act_fp16(__half* __restrict__ data,
                                    const __half* __restrict__ bias,
                                    const __half* __restrict__ residual,
                                    int total, int C, int actType) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    float v = __half2float(data[idx]) + __half2float(bias[c]);
    if (residual) {
        v += __half2float(residual[idx]);
    }
    data[idx] = __float2half(d_act(v, actType));
}

// Add bias only (no residual, optional activation)
__global__ void k_bias_act_fp16(__half* __restrict__ data,
                                const __half* __restrict__ bias,
                                int total, int C, int actType) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    float v = __half2float(data[idx]) + __half2float(bias[c]);
    data[idx] = __float2half(d_act(v, actType));
}

// Global average pool [B, 64, C] -> [B, C]
__global__ void k_gap_fp16(const __half* __restrict__ in, __half* __restrict__ out, int batch, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * C) return;
    int c = idx % C;
    int b = idx / C;
    float sum = 0.0f;
    const __half* base = in + b * 64 * C + c;
    for (int sq = 0; sq < 64; ++sq) {
        sum += __half2float(base[sq * C]);
    }
    out[idx] = __float2half(sum * (1.0f / 64.0f));
}

// SE scale+shift+residual+act: data[b, sq, c] = act(data[b, sq, c] * sigmoid(se[b, c]) + se[b, C + c] + res[b, sq, c])
// Note: data already has c2.b added before GAP.
__global__ void k_se_scale_res_act_fp16(__half* __restrict__ data,
                                        const __half* __restrict__ seOut,
                                        const __half* __restrict__ residual,
                                        int batch, int C, int actType) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * 64 * C;
    if (idx >= total) return;
    int c = idx % C;
    int b = idx / (64 * C);

    float v = __half2float(data[idx]);
    float g = __half2float(seOut[b * 2 * C + c]);
    float s = 1.0f / (1.0f + expf(-g));
    float sh = __half2float(seOut[b * 2 * C + C + c]);
    v = v * s + sh;
    if (residual) {
        v += __half2float(residual[idx]);
    }
    data[idx] = __float2half(d_act(v, actType));
}

// Convert NHWC [B, 64, C] -> NCHW [B, C, 64] (used before Classical FC heads which expect NCHW flatten)
__global__ void k_nhwc_to_nchw_fp16(const __half* __restrict__ in, __half* __restrict__ out, int batch, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * 64 * C;
    if (idx >= total) return;
    int c = idx % C;
    int sq = (idx / C) & 63;
    int b = idx / (C * 64);
    out[b * (C * 64) + c * 64 + sq] = in[idx];
}

__global__ void k_fp16_to_fp32(const __half* __restrict__ in, float* __restrict__ out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) out[idx] = __half2float(in[idx]);
}

struct AttnMapEntry {
    int16_t fromSq;
    int16_t toSq;
    int8_t promoType; // 0=normal/queen, 1=knight, 2=bishop, 3=rook
};

__global__ void k_attn_map_to_1858_fp32(const __half* __restrict__ attnMat,
                                        const __half* __restrict__ attnPpo,
                                        const AttnMapEntry* __restrict__ mapEntries,
                                        float* __restrict__ outPolF32,
                                        int batch) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * LC0_POLICY_SIZE;
    if (idx >= total) return;
    int b = idx / LC0_POLICY_SIZE;
    int p = idx % LC0_POLICY_SIZE;
    AttnMapEntry e = mapEntries[p];
    float val = __half2float(attnMat[b * 4096 + e.fromSq * 64 + e.toSq]);
    if (e.fromSq >= 48 && e.fromSq <= 55 && e.toSq >= 56 && e.toSq <= 63) {
        // ppo layout: [batch, 64, 4] where channels are 0=Q, 1=R, 2=B, 3=N
        const __half* ppo = attnPpo + (b * 64 + e.toSq) * 4;
        float nOff = __half2float(ppo[3]);
        if (e.promoType == 0)      val += __half2float(ppo[0]) + nOff; // Queen
        else if (e.promoType == 2) val += __half2float(ppo[2]) + nOff; // Bishop
        else if (e.promoType == 3) val += __half2float(ppo[1]) + nOff; // Rook
        // promoType == 1 (Knight) uses base attnMat[from, to]
    }
    outPolF32[idx] = val;
}

void upload_fp16(const std::vector<float>& src, __half*& dst) {
    if (src.empty()) { dst = nullptr; return; }
    std::vector<__half> h(src.size());
    for (size_t i = 0; i < src.size(); ++i) h[i] = __float2half(src[i]);
    cudaMalloc(&dst, src.size() * sizeof(__half));
    cudaMemcpy(dst, h.data(), src.size() * sizeof(__half), cudaMemcpyHostToDevice);
}

void upload_conv_weights_fp16(const std::vector<float>& src, int outC, int inC, int kSize, __half*& dst) {
    if (src.empty() || outC <= 0 || inC <= 0 || src.size() != size_t(outC) * size_t(inC) * size_t(kSize)) {
        dst = nullptr;
        return;
    }
    // Convert OIHW [outC, inC, kSize] -> HWIO [kSize, inC, outC] (i.e. [K, N] for NHWC im2col)
    std::vector<__half> h(src.size());
    for (int oc = 0; oc < outC; ++oc) {
        for (int ic = 0; ic < inC; ++ic) {
            for (int k = 0; k < kSize; ++k) {
                h[(k * inC + ic) * outC + oc] = __float2half(src[(oc * inC + ic) * kSize + k]);
            }
        }
    }
    cudaMalloc(&dst, src.size() * sizeof(__half));
    cudaMemcpy(dst, h.data(), src.size() * sizeof(__half), cudaMemcpyHostToDevice);
}

// Transpose [outC, inC] -> [inC, outC] and upload as FP16
void upload_fc_transposed_fp16(const std::vector<float>& src, int rowsOut, int colsIn, __half*& dst) {
    if (src.empty() || rowsOut <= 0 || colsIn <= 0 || src.size() != size_t(rowsOut) * size_t(colsIn)) {
        dst = nullptr;
        return;
    }
    std::vector<__half> h(src.size());
    for (int r = 0; r < rowsOut; ++r) {
        for (int c = 0; c < colsIn; ++c) {
            h[c * rowsOut + r] = __float2half(src[r * colsIn + c]);
        }
    }
    cudaMalloc(&dst, src.size() * sizeof(__half));
    cudaMemcpy(dst, h.data(), src.size() * sizeof(__half), cudaMemcpyHostToDevice);
}

struct GpuConv {
    __half* w{nullptr};
    __half* b{nullptr};
    int outC{0};
    int inC{0};
    int kSize{0}; // 9 or 1
};

struct GpuSE {
    __half* w1{nullptr};
    __half* b1{nullptr};
    __half* w2{nullptr};
    __half* b2{nullptr};
    int seC{0};
};

struct GpuResidual {
    GpuConv c1;
    GpuConv c2;
    GpuSE se;
    bool hasSe{false};
};

class CudaPbBackend final : public INeuralBackend {
public:
    CudaPbBackend(const PbNet& net, std::string path)
        : net_(net), path_(std::move(path)) {
        cublasCreate(&cublas_);
        cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH);
        cudaStreamCreate(&stream_);
        cublasSetStream(cublas_, stream_);

        C_ = net.filters;
        act_ = net.defaultActivation;

        // Input conv: [112 -> C, 3x3]
        input_.inC = LC0_INPUT_PLANES;
        input_.outC = C_;
        input_.kSize = 9;
        upload_conv_weights_fp16(net.input.weights, C_, LC0_INPUT_PLANES, 9, input_.w);
        upload_fp16(net.input.biases, input_.b);

        residuals_.resize(net.blocks);
        for (int i = 0; i < net.blocks; ++i) {
            residuals_[i].c1.inC = C_;
            residuals_[i].c1.outC = C_;
            residuals_[i].c1.kSize = 9;
            upload_conv_weights_fp16(net.residuals[i].conv1.weights, C_, C_, 9, residuals_[i].c1.w);
            upload_fp16(net.residuals[i].conv1.biases, residuals_[i].c1.b);

            residuals_[i].c2.inC = C_;
            residuals_[i].c2.outC = C_;
            residuals_[i].c2.kSize = 9;
            upload_conv_weights_fp16(net.residuals[i].conv2.weights, C_, C_, 9, residuals_[i].c2.w);
            upload_fp16(net.residuals[i].conv2.biases, residuals_[i].c2.b);

            residuals_[i].hasSe = net.residuals[i].hasSe;
            if (net.residuals[i].hasSe) {
                int seC = static_cast<int>(net.residuals[i].se.b1.size());
                residuals_[i].se.seC = seC;
                upload_fc_transposed_fp16(net.residuals[i].se.w1, seC, C_, residuals_[i].se.w1);
                upload_fp16(net.residuals[i].se.b1, residuals_[i].se.b1);
                upload_fc_transposed_fp16(net.residuals[i].se.w2, 2 * C_, seC, residuals_[i].se.w2);
                upload_fp16(net.residuals[i].se.b2, residuals_[i].se.b2);
            }
        }

        // Policy head
        isAttnPolicy_ = (net.policyFormat == 3);
        if (isAttnPolicy_) {
            attnEmbAct_ = (net.networkFormat <= 4) ? 3 : act_;
            dModel_ = static_cast<int>(net.ipPolB.size());
            upload_fc_transposed_fp16(net.ipPolW, dModel_, C_, d_ipPolW_);
            upload_fp16(net.ipPolB, d_ipPolB_);
            upload_fc_transposed_fp16(net.ip2PolW, dModel_, dModel_, d_ip2PolW_);
            upload_fp16(net.ip2PolB, d_ip2PolB_);
            upload_fc_transposed_fp16(net.ip3PolW, dModel_, dModel_, d_ip3PolW_);
            upload_fp16(net.ip3PolB, d_ip3PolB_);
            upload_fc_transposed_fp16(net.ip4PolW, 4, dModel_, d_ip4PolW_);

            // Build 1858 -> (fromSq, toSq, promoType) lookup matching Lc0Encoder::init()
            std::vector<AttnMapEntry> hostMap(LC0_POLICY_SIZE, { 0, 0, 0 });
            int mIdx = 0;
            auto is_queen_or_knight = [](int from, int to) {
                if (from == to) return false;
                int fx = from & 7, fy = from >> 3;
                int tx = to & 7,   ty = to >> 3;
                int dx = std::abs(tx - fx);
                int dy = std::abs(ty - fy);
                return (dx == 0 || dy == 0 || dx == dy) ||
                       (dx == 1 && dy == 2) || (dx == 2 && dy == 1);
            };
            for (int from = 0; from < 64; ++from) {
                for (int to = 0; to < 64; ++to) {
                    if (is_queen_or_knight(from, to) && mIdx < LC0_POLICY_SIZE) {
                        hostMap[mIdx++] = { static_cast<int16_t>(from), static_cast<int16_t>(to), 0 };
                    }
                }
            }
            for (int f = 0; f < 8; ++f) {
                int from = 6 * 8 + f;
                for (int df : { -1, 0, 1 }) {
                    int tf = f + df;
                    if (tf >= 0 && tf < 8) {
                        int to = 7 * 8 + tf;
                        for (int8_t p = 1; p <= 3; ++p) {
                            if (mIdx < LC0_POLICY_SIZE) {
                                hostMap[mIdx++] = { static_cast<int16_t>(from), static_cast<int16_t>(to), p };
                            }
                        }
                    }
                }
            }
            cudaMalloc(&d_attnMap_, LC0_POLICY_SIZE * sizeof(AttnMapEntry));
            cudaMemcpy(d_attnMap_, hostMap.data(), LC0_POLICY_SIZE * sizeof(AttnMapEntry), cudaMemcpyHostToDevice);
            cudaMalloc(&d_attnK_, MAX_BATCH * 64 * dModel_ * sizeof(__half));
            cudaMalloc(&d_attnMat_, MAX_BATCH * 4096 * sizeof(__half));
            cudaMalloc(&d_attnPpo_, MAX_BATCH * 64 * 4 * sizeof(__half));
        } else {
            if (!net.policy1.biases.empty()) {
                hasPol1_ = true;
                pol1_.inC = C_;
                pol1_.outC = static_cast<int>(net.policy1.biases.size());
                pol1_.kSize = 9;
                upload_conv_weights_fp16(net.policy1.weights, pol1_.outC, pol1_.inC, 9, pol1_.w);
                upload_fp16(net.policy1.biases, pol1_.b);
            }
            pol_.inC = hasPol1_ ? pol1_.outC : C_;
            pol_.outC = static_cast<int>(net.policy.biases.size());
            pol_.kSize = (net.policy.weights.size() == size_t(pol_.inC * pol_.outC * 9)) ? 9 : 1;
            upload_conv_weights_fp16(net.policy.weights, pol_.outC, pol_.inC, pol_.kSize, pol_.w);
            upload_fp16(net.policy.biases, pol_.b);

            if (!net.ipPolW.empty()) {
                int polIn = pol_.outC * 64;
                upload_fc_transposed_fp16(net.ipPolW, LC0_POLICY_SIZE, polIn, d_ipPolW_);
                upload_fp16(net.ipPolB, d_ipPolB_);
            }
        }

        // Value head
        valConv_.inC = C_;
        valConv_.outC = static_cast<int>(net.value.biases.size());
        valConv_.kSize = 1;
        upload_conv_weights_fp16(net.value.weights, valConv_.outC, valConv_.inC, 1, valConv_.w);
        upload_fp16(net.value.biases, valConv_.b);

        int valFlat = valConv_.outC * 64;
        valHidden_ = static_cast<int>(net.ip1ValB.size());
        valOutDim_ = static_cast<int>(net.ip2ValB.size());
        upload_fc_transposed_fp16(net.ip1ValW, valHidden_, valFlat, d_ip1ValW_);
        upload_fp16(net.ip1ValB, d_ip1ValB_);
        upload_fc_transposed_fp16(net.ip2ValW, valOutDim_, valHidden_, d_ip2ValW_);
        upload_fp16(net.ip2ValB, d_ip2ValB_);

        // Scratch buffers
        cudaMalloc(&d_inF32_, MAX_BATCH * LC0_INPUT_SIZE * sizeof(float));
        cudaMalloc(&d_bufA_, MAX_BATCH * 64 * std::max(C_, 128) * sizeof(__half));
        cudaMalloc(&d_bufB_, MAX_BATCH * 64 * std::max(C_, 128) * sizeof(__half));
        cudaMalloc(&d_bufC_, MAX_BATCH * 64 * std::max(C_, 128) * sizeof(__half));
        cudaMalloc(&d_col_,  MAX_BATCH * 64 * 9 * std::max(C_, LC0_INPUT_PLANES) * sizeof(__half));
        cudaMalloc(&d_seGap_, MAX_BATCH * C_ * sizeof(__half));
        cudaMalloc(&d_seH1_,  MAX_BATCH * std::max(net.seChannels, 64) * sizeof(__half));
        cudaMalloc(&d_seOut_, MAX_BATCH * 2 * C_ * sizeof(__half));
        cudaMalloc(&d_polOut_, MAX_BATCH * LC0_POLICY_SIZE * sizeof(__half));
        cudaMalloc(&d_polF32_, MAX_BATCH * LC0_POLICY_SIZE * sizeof(float));
        cudaMalloc(&d_valH1_, MAX_BATCH * valHidden_ * sizeof(__half));
        cudaMalloc(&d_valOut_, MAX_BATCH * valOutDim_ * sizeof(__half));
        cudaMalloc(&d_valF32_, MAX_BATCH * valOutDim_ * sizeof(float));

        cudaHostAlloc(&h_inF32_, MAX_BATCH * LC0_INPUT_SIZE * sizeof(float), cudaHostAllocDefault);
        cudaHostAlloc(&h_polF32_, MAX_BATCH * LC0_POLICY_SIZE * sizeof(float), cudaHostAllocDefault);
        cudaHostAlloc(&h_valF32_, MAX_BATCH * valOutDim_ * sizeof(float), cudaHostAllocDefault);
        graphs_.assign(MAX_BATCH + 1, nullptr);
        graphState_.assign(MAX_BATCH + 1, 0);
    }

    ~CudaPbBackend() override {
        for (cudaGraphExec_t exec : graphs_) {
            if (exec) cudaGraphExecDestroy(exec);
        }
        cudaFreeHost(h_inF32_);
        cudaFreeHost(h_polF32_);
        cudaFreeHost(h_valF32_);
        auto freeConv = [](GpuConv& c) { cudaFree(c.w); cudaFree(c.b); };
        freeConv(input_);
        for (auto& r : residuals_) {
            freeConv(r.c1);
            freeConv(r.c2);
            if (r.hasSe) {
                cudaFree(r.se.w1); cudaFree(r.se.b1);
                cudaFree(r.se.w2); cudaFree(r.se.b2);
            }
        }
        if (hasPol1_) freeConv(pol1_);
        freeConv(pol_);
        cudaFree(d_ipPolW_); cudaFree(d_ipPolB_);
        cudaFree(d_ip2PolW_); cudaFree(d_ip2PolB_);
        cudaFree(d_ip3PolW_); cudaFree(d_ip3PolB_);
        cudaFree(d_ip4PolW_);
        cudaFree(d_attnMap_); cudaFree(d_attnK_); cudaFree(d_attnMat_); cudaFree(d_attnPpo_);
        freeConv(valConv_);
        cudaFree(d_ip1ValW_); cudaFree(d_ip1ValB_);
        cudaFree(d_ip2ValW_); cudaFree(d_ip2ValB_);
        cudaFree(d_inF32_); cudaFree(d_bufA_); cudaFree(d_bufB_); cudaFree(d_bufC_);
        cudaFree(d_col_); cudaFree(d_seGap_); cudaFree(d_seH1_); cudaFree(d_seOut_);
        cudaFree(d_polOut_); cudaFree(d_polF32_);
        cudaFree(d_valH1_); cudaFree(d_valOut_); cudaFree(d_valF32_);
        cublasDestroy(cublas_);
        cudaStreamDestroy(stream_);
    }

    bool load_weights(const std::string&) override { return true; }
    std::string backend_name() const override { return "Native-PB-CUDA-FP16"; }

    void evaluate_batch(const std::vector<Lc0InputTensor>& inputs,
                        const std::vector<const Position*>& /*positions*/,
                        std::vector<NNOutput>& outputs) override {
        const size_t totalBatch = inputs.size();
        outputs.resize(totalBatch);
        if (totalBatch == 0) return;

        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t offset = 0; offset < totalBatch; offset += MAX_BATCH) {
            int b = static_cast<int>(std::min<size_t>(MAX_BATCH, totalBatch - offset));
            eval_chunk(inputs.data() + offset, b, outputs.data() + offset);
        }
    }

private:
    void gemm_fp16(int M, int N, int K, const __half* A, const __half* B, __half* C) {
        // Row-major C[M, N] = A[M, K] * B[K, N]  <=>  Col-major C^T[N, M] = B^T[N, K] * A^T[K, M]
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(cublas_,
                     CUBLAS_OP_N, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     B, CUDA_R_16F, N,
                     A, CUDA_R_16F, K,
                     &beta,
                     C, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::cerr << "info string cublasGemmEx failed with status=" << int(st) << std::endl;
            }
        }
    }

    void run_conv(const GpuConv& conv, int batch, const __half* in, __half* out) {
        int M = batch * 64;
        int K = conv.inC * conv.kSize;
        int N = conv.outC;
        if (conv.kSize == 9) {
            int total = M * K;
            int threads = 256;
            int blocks = (total + threads - 1) / threads;
            k_im2col_3x3_nhwc_fp16<<<blocks, threads, 0, stream_>>>(in, d_col_, batch, conv.inC);
            gemm_fp16(M, N, K, d_col_, conv.w, out);
        } else {
            gemm_fp16(M, N, K, in, conv.w, out);
        }
    }

    void launch_network(int batch) {
        int threads = 256;
        int inTotal = batch * 64 * LC0_INPUT_PLANES;
        k_nchw_to_nhwc_fp16<<<(inTotal + 255) / 256, threads, 0, stream_>>>(d_inF32_, d_bufA_, batch, LC0_INPUT_PLANES);

        __half* bufB = d_bufB_;
        __half* bufC = d_bufC_;

        // Input conv
        run_conv(input_, batch, d_bufA_, bufB);
        int cTotal = batch * 64 * C_;
        k_bias_act_fp16<<<(cTotal + 255) / 256, threads, 0, stream_>>>(bufB, input_.b, cTotal, C_, act_);

        // Residual tower (bufB holds current trunk)
        for (const auto& res : residuals_) {
            run_conv(res.c1, batch, bufB, d_bufA_);
            k_bias_act_fp16<<<(cTotal + 255) / 256, threads, 0, stream_>>>(d_bufA_, res.c1.b, cTotal, C_, act_);

            run_conv(res.c2, batch, d_bufA_, bufC);
            if (res.hasSe) {
                k_bias_act_fp16<<<(cTotal + 255) / 256, threads, 0, stream_>>>(bufC, res.c2.b, cTotal, C_, 0);
                k_gap_fp16<<<(batch * C_ + 255) / 256, threads, 0, stream_>>>(bufC, d_seGap_, batch, C_);
                gemm_fp16(batch, res.se.seC, C_, d_seGap_, res.se.w1, d_seH1_);
                k_bias_act_fp16<<<(batch * res.se.seC + 255) / 256, threads, 0, stream_>>>(d_seH1_, res.se.b1, batch * res.se.seC, res.se.seC, act_);
                gemm_fp16(batch, 2 * C_, res.se.seC, d_seH1_, res.se.w2, d_seOut_);
                k_bias_act_fp16<<<(batch * 2 * C_ + 255) / 256, threads, 0, stream_>>>(d_seOut_, res.se.b2, batch * 2 * C_, 2 * C_, 0);
                k_se_scale_res_act_fp16<<<(cTotal + 255) / 256, threads, 0, stream_>>>(bufC, d_seOut_, bufB, batch, C_, act_);
            } else {
                k_bias_res_act_fp16<<<(cTotal + 255) / 256, threads, 0, stream_>>>(bufC, res.c2.b, bufB, cTotal, C_, act_);
            }
            std::swap(bufB, bufC);
        }

        // Policy head (bufB is trunk)
        if (isAttnPolicy_) {
            // 1. Embedding: E = embAct(X * ipPolW + ipPolB) -> d_bufA_ [batch*64, dModel]
            gemm_fp16(batch * 64, dModel_, C_, bufB, d_ipPolW_, d_bufA_);
            int eTot = batch * 64 * dModel_;
            k_bias_act_fp16<<<(eTot + 255) / 256, threads, 0, stream_>>>(d_bufA_, d_ipPolB_, eTot, dModel_, attnEmbAct_);
            // 2. Q = E * ip2PolW + ip2PolB -> bufC, K = E * ip3PolW + ip3PolB -> d_attnK_
            gemm_fp16(batch * 64, dModel_, dModel_, d_bufA_, d_ip2PolW_, bufC);
            k_bias_act_fp16<<<(eTot + 255) / 256, threads, 0, stream_>>>(bufC, d_ip2PolB_, eTot, dModel_, 0);
            gemm_fp16(batch * 64, dModel_, dModel_, d_bufA_, d_ip3PolW_, d_attnK_);
            k_bias_act_fp16<<<(eTot + 255) / 256, threads, 0, stream_>>>(d_attnK_, d_ip3PolB_, eTot, dModel_, 0);
            // 3. Promotion offsets: K * ip4PolW -> d_attnPpo_ [batch*64, 4]
            gemm_fp16(batch * 64, 4, dModel_, d_attnK_, d_ip4PolW_, d_attnPpo_);
            // 4. Q * K^T / sqrt(dModel) -> d_attnMat_ [batch, 64, 64]
            const float attnScale = 1.0f / std::sqrt(static_cast<float>(dModel_));
            const float betaZero = 0.0f;
            for (int b = 0; b < batch; ++b) {
                const __half* Kb = d_attnK_ + b * 64 * dModel_;
                const __half* Qb = bufC + b * 64 * dModel_;
                __half* Mb = d_attnMat_ + b * 4096;
                cublasGemmEx(cublas_,
                             CUBLAS_OP_T, CUBLAS_OP_N,
                             64, 64, dModel_,
                             &attnScale,
                             Kb, CUDA_R_16F, dModel_,
                             Qb, CUDA_R_16F, dModel_,
                             &betaZero,
                             Mb, CUDA_R_16F, 64,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            // 5. Map [batch, 64, 64] + [batch, 64, 4] -> d_polF32_ [batch, 1858]
            int polTot = batch * LC0_POLICY_SIZE;
            k_attn_map_to_1858_fp32<<<(polTot + 255) / 256, threads, 0, stream_>>>(
                d_attnMat_, d_attnPpo_, d_attnMap_, d_polF32_, batch);
        } else {
            __half* polIn = bufB;
            if (hasPol1_) {
                run_conv(pol1_, batch, bufB, d_bufA_);
                int p1Tot = batch * 64 * pol1_.outC;
                k_bias_act_fp16<<<(p1Tot + 255) / 256, threads, 0, stream_>>>(d_bufA_, pol1_.b, p1Tot, pol1_.outC, act_);
                polIn = d_bufA_;
            }
            run_conv(pol_, batch, polIn, bufC);
            int pTot = batch * 64 * pol_.outC;
            k_bias_act_fp16<<<(pTot + 255) / 256, threads, 0, stream_>>>(bufC, pol_.b, pTot, pol_.outC, act_);

            if (d_ipPolW_) {
                k_nhwc_to_nchw_fp16<<<(pTot + 255) / 256, threads, 0, stream_>>>(bufC, d_bufA_, batch, pol_.outC);
                gemm_fp16(batch, LC0_POLICY_SIZE, pol_.outC * 64, d_bufA_, d_ipPolW_, d_polOut_);
                k_bias_act_fp16<<<(batch * LC0_POLICY_SIZE + 255) / 256, threads, 0, stream_>>>(
                    d_polOut_, d_ipPolB_, batch * LC0_POLICY_SIZE, LC0_POLICY_SIZE, 0);
                k_fp16_to_fp32<<<(batch * LC0_POLICY_SIZE + 255) / 256, threads, 0, stream_>>>(
                    d_polOut_, d_polF32_, batch * LC0_POLICY_SIZE);
            }
        }

        // Value head
        run_conv(valConv_, batch, bufB, d_bufA_);
        int vTot = batch * 64 * valConv_.outC;
        k_bias_act_fp16<<<(vTot + 255) / 256, threads, 0, stream_>>>(d_bufA_, valConv_.b, vTot, valConv_.outC, act_);
        k_nhwc_to_nchw_fp16<<<(vTot + 255) / 256, threads, 0, stream_>>>(d_bufA_, bufC, batch, valConv_.outC);
        gemm_fp16(batch, valHidden_, valConv_.outC * 64, bufC, d_ip1ValW_, d_valH1_);
        k_bias_act_fp16<<<(batch * valHidden_ + 255) / 256, threads, 0, stream_>>>(d_valH1_, d_ip1ValB_, batch * valHidden_, valHidden_, act_);
        gemm_fp16(batch, valOutDim_, valHidden_, d_valH1_, d_ip2ValW_, d_valOut_);
        k_bias_act_fp16<<<(batch * valOutDim_ + 255) / 256, threads, 0, stream_>>>(d_valOut_, d_ip2ValB_, batch * valOutDim_, valOutDim_, 0);
        k_fp16_to_fp32<<<(batch * valOutDim_ + 255) / 256, threads, 0, stream_>>>(d_valOut_, d_valF32_, batch * valOutDim_);
    }

    void eval_chunk(const Lc0InputTensor* inputs, int batch, NNOutput* out) {
        for (int i = 0; i < batch; ++i) {
            std::copy(inputs[i].begin(), inputs[i].end(), h_inF32_ + i * LC0_INPUT_SIZE);
        }
        cudaMemcpyAsync(d_inF32_, h_inF32_, size_t(batch) * LC0_INPUT_SIZE * sizeof(float),
                        cudaMemcpyHostToDevice, stream_);

        if (graphs_[batch]) {
            cudaGraphLaunch(graphs_[batch], stream_);
        } else if (graphState_[batch] == 0) {
            // Warmup call so cuBLAS initializes any internal workspace before graph capture
            graphState_[batch] = 1;
            launch_network(batch);
        } else if (graphState_[batch] == 1) {
            graphState_[batch] = 2;
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                launch_network(batch);
                if (cudaStreamEndCapture(stream_, &graph) == cudaSuccess && graph) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                        graphs_[batch] = exec;
                    }
                    cudaGraphDestroy(graph);
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    cudaGetLastError();
                }
            } else {
                cudaGetLastError();
            }
            if (graphs_[batch]) {
                cudaGraphLaunch(graphs_[batch], stream_);
            } else {
                launch_network(batch);
            }
        } else {
            launch_network(batch);
        }

        cudaMemcpyAsync(h_polF32_, d_polF32_, size_t(batch) * LC0_POLICY_SIZE * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(h_valF32_, d_valF32_, size_t(batch) * valOutDim_ * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        cudaError_t cerr = cudaGetLastError();
        if (cerr != cudaSuccess) {
            static bool errPrinted = false;
            if (!errPrinted) {
                errPrinted = true;
                std::cerr << "info string CUDA error: " << cudaGetErrorString(cerr) << std::endl;
            }
        }

        for (int i = 0; i < batch; ++i) {
            std::copy_n(h_polF32_ + i * LC0_POLICY_SIZE, LC0_POLICY_SIZE, out[i].policy.begin());
            if (valOutDim_ >= 3) {
                float w = h_valF32_[i * valOutDim_ + 0];
                float d = h_valF32_[i * valOutDim_ + 1];
                float l = h_valF32_[i * valOutDim_ + 2];
                float m = std::max({ w, d, l });
                float ew = std::exp(w - m), ed = std::exp(d - m), el = std::exp(l - m);
                float es = ew + ed + el;
                out[i].value = std::clamp((ew - el) / es, -1.0f, 1.0f);
            } else {
                out[i].value = std::tanh(h_valF32_[i * valOutDim_]);
            }
        }
    }

    PbNet net_;
    std::string path_;
    cublasHandle_t cublas_{nullptr};
    std::mutex mutex_;

    int C_{0};
    int act_{1};
    bool hasPol1_{false};
    bool isAttnPolicy_{false};
    int dModel_{0};
    int attnEmbAct_{3};
    int valHidden_{128};
    int valOutDim_{1};

    GpuConv input_;
    std::vector<GpuResidual> residuals_;
    GpuConv pol1_, pol_;
    __half* d_ipPolW_{nullptr};
    __half* d_ipPolB_{nullptr};
    __half* d_ip2PolW_{nullptr};
    __half* d_ip2PolB_{nullptr};
    __half* d_ip3PolW_{nullptr};
    __half* d_ip3PolB_{nullptr};
    __half* d_ip4PolW_{nullptr};
    AttnMapEntry* d_attnMap_{nullptr};
    __half* d_attnK_{nullptr};
    __half* d_attnMat_{nullptr};
    __half* d_attnPpo_{nullptr};
    GpuConv valConv_;
    __half* d_ip1ValW_{nullptr};
    __half* d_ip1ValB_{nullptr};
    __half* d_ip2ValW_{nullptr};
    __half* d_ip2ValB_{nullptr};

    float* d_inF32_{nullptr};
    __half* d_bufA_{nullptr};
    __half* d_bufB_{nullptr};
    __half* d_bufC_{nullptr};
    __half* d_col_{nullptr};
    __half* d_seGap_{nullptr};
    __half* d_seH1_{nullptr};
    __half* d_seOut_{nullptr};
    __half* d_polOut_{nullptr};
    float* d_polF32_{nullptr};
    __half* d_valH1_{nullptr};
    __half* d_valOut_{nullptr};
    float* d_valF32_{nullptr};

    cudaStream_t stream_{nullptr};
    float* h_inF32_{nullptr};
    float* h_polF32_{nullptr};
    float* h_valF32_{nullptr};
    std::vector<cudaGraphExec_t> graphs_;
    std::vector<uint8_t> graphState_;
};

} // namespace

std::unique_ptr<INeuralBackend> create_cuda_pb_backend(const std::string& weightsPath, const PbNet& net) {
    if (!net.is_supported_classical_or_se_resnet()) {
        return nullptr;
    }
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount == 0) {
        return nullptr;
    }
    auto ptr = std::make_unique<CudaPbBackend>(net, weightsPath);
    std::cout << "info string Loaded native PB/PB.GZ (" << ptr->backend_name()
              << ", " << net.blocks << "x" << net.filters << "): " << weightsPath << std::endl;
    return ptr;
}

} // namespace axiom
