#include "pb_loader.hpp"
#include "miniz.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

namespace axiom {

namespace {

float half_to_float(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

class PbReader {
public:
    PbReader(const uint8_t* data, size_t size) : ptr_(data), end_(data + size) {}

    bool eof() const { return ptr_ >= end_; }

    bool read_varint(uint64_t& val) {
        val = 0;
        int shift = 0;
        while (ptr_ < end_) {
            uint8_t b = *ptr_++;
            val |= uint64_t(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0) return true;
            shift += 7;
            if (shift >= 64) return false;
        }
        return false;
    }

    bool read_fixed32(uint32_t& val) {
        if (ptr_ + 4 > end_) return false;
        std::memcpy(&val, ptr_, 4);
        ptr_ += 4;
        return true;
    }

    bool read_float(float& val) {
        if (ptr_ + 4 > end_) return false;
        std::memcpy(&val, ptr_, 4);
        ptr_ += 4;
        return true;
    }

    bool read_bytes(const uint8_t*& outPtr, size_t& outLen) {
        uint64_t len = 0;
        if (!read_varint(len)) return false;
        if (ptr_ + len > end_) return false;
        outPtr = ptr_;
        outLen = static_cast<size_t>(len);
        ptr_ += len;
        return true;
    }

    bool skip_field(uint32_t wireType) {
        uint64_t dummy = 0;
        const uint8_t* p = nullptr;
        size_t len = 0;
        switch (wireType) {
            case 0: return read_varint(dummy);
            case 1: if (ptr_ + 8 > end_) return false; ptr_ += 8; return true;
            case 2: return read_bytes(p, len);
            case 5: if (ptr_ + 4 > end_) return false; ptr_ += 4; return true;
            default: return false;
        }
    }

private:
    const uint8_t* ptr_;
    const uint8_t* end_;
};

std::vector<float> parse_layer(const uint8_t* data, size_t size, int encoding) {
    PbReader r(data, size);
    float minVal = 0.0f;
    float maxVal = 0.0f;
    const uint8_t* params = nullptr;
    size_t paramsLen = 0;

    while (!r.eof()) {
        uint64_t tag = 0;
        if (!r.read_varint(tag)) break;
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wire  = static_cast<uint32_t>(tag & 7);
        if (field == 1 && wire == 5) {
            r.read_float(minVal);
        } else if (field == 2 && wire == 5) {
            r.read_float(maxVal);
        } else if (field == 3 && wire == 2) {
            r.read_bytes(params, paramsLen);
        } else {
            if (!r.skip_field(wire)) break;
        }
    }

    std::vector<float> out;
    if (!params || paramsLen < 2) return out;
    size_t count = paramsLen / 2;
    out.resize(count);

    if (encoding == 2) {
        // FLOAT16
        for (size_t i = 0; i < count; ++i) {
            uint16_t h;
            std::memcpy(&h, params + i * 2, 2);
            out[i] = half_to_float(h);
        }
    } else {
        // LINEAR16
        float range = maxVal - minVal;
        for (size_t i = 0; i < count; ++i) {
            uint16_t q;
            std::memcpy(&q, params + i * 2, 2);
            out[i] = minVal + range * (static_cast<float>(q) / 65535.0f);
        }
    }
    return out;
}

PbConvBlock parse_conv_block(const uint8_t* data, size_t size, int encoding) {
    PbConvBlock cb;
    std::vector<float> bnGammas, bnBetas, bnMeans, bnStddivs;

    PbReader r(data, size);
    while (!r.eof()) {
        uint64_t tag = 0;
        if (!r.read_varint(tag)) break;
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wire  = static_cast<uint32_t>(tag & 7);
        const uint8_t* sub = nullptr;
        size_t subLen = 0;
        if (wire == 2 && field >= 1 && field <= 6) {
            r.read_bytes(sub, subLen);
            if (field == 1) cb.weights = parse_layer(sub, subLen, encoding);
            else if (field == 2) cb.biases = parse_layer(sub, subLen, encoding);
            else if (field == 3) bnMeans = parse_layer(sub, subLen, encoding);
            else if (field == 4) bnStddivs = parse_layer(sub, subLen, encoding);
            else if (field == 5) bnGammas = parse_layer(sub, subLen, encoding);
            else if (field == 6) bnBetas = parse_layer(sub, subLen, encoding);
        } else {
            if (!r.skip_field(wire)) break;
        }
    }

    // Fold BatchNorm into weights & biases if BN parameters are present
    size_t outC = cb.biases.size();
    if (outC == 0 && !bnMeans.empty()) {
        outC = bnMeans.size();
        cb.biases.assign(outC, 0.0f);
    }
    if (outC > 0 && !bnMeans.empty() && !bnStddivs.empty()) {
        cb.hasBn = true;
        size_t fanIn = cb.weights.size() / outC;
        for (size_t oc = 0; oc < outC; ++oc) {
            float gamma = (oc < bnGammas.size()) ? bnGammas[oc] : 1.0f;
            float beta  = (oc < bnBetas.size())  ? bnBetas[oc]  : 0.0f;
            float mean  = bnMeans[oc];
            float var   = bnStddivs[oc];
            float scale = gamma / std::sqrt(var + 1e-5f);
            for (size_t k = 0; k < fanIn; ++k) {
                cb.weights[oc * fanIn + k] *= scale;
            }
            cb.biases[oc] = (cb.biases[oc] - mean) * scale + beta;
        }
    }
    return cb;
}

PbSEUnit parse_se_unit(const uint8_t* data, size_t size, int encoding) {
    PbSEUnit se;
    PbReader r(data, size);
    while (!r.eof()) {
        uint64_t tag = 0;
        if (!r.read_varint(tag)) break;
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wire  = static_cast<uint32_t>(tag & 7);
        const uint8_t* sub = nullptr;
        size_t subLen = 0;
        if (wire == 2 && field >= 1 && field <= 4) {
            r.read_bytes(sub, subLen);
            if (field == 1) se.w1 = parse_layer(sub, subLen, encoding);
            else if (field == 2) se.b1 = parse_layer(sub, subLen, encoding);
            else if (field == 3) se.w2 = parse_layer(sub, subLen, encoding);
            else if (field == 4) se.b2 = parse_layer(sub, subLen, encoding);
        } else {
            if (!r.skip_field(wire)) break;
        }
    }
    return se;
}

PbResidual parse_residual(const uint8_t* data, size_t size, int encoding) {
    PbResidual res;
    PbReader r(data, size);
    while (!r.eof()) {
        uint64_t tag = 0;
        if (!r.read_varint(tag)) break;
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wire  = static_cast<uint32_t>(tag & 7);
        const uint8_t* sub = nullptr;
        size_t subLen = 0;
        if (wire == 2 && field >= 1 && field <= 3) {
            r.read_bytes(sub, subLen);
            if (field == 1) res.conv1 = parse_conv_block(sub, subLen, encoding);
            else if (field == 2) res.conv2 = parse_conv_block(sub, subLen, encoding);
            else if (field == 3) {
                res.se = parse_se_unit(sub, subLen, encoding);
                res.hasSe = !res.se.w1.empty();
            }
        } else {
            if (!r.skip_field(wire)) break;
        }
    }
    return res;
}

void parse_network_format(const uint8_t* data, size_t size, PbNet& net) {
    PbReader r(data, size);
    while (!r.eof()) {
        uint64_t tag = 0;
        if (!r.read_varint(tag)) break;
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wire  = static_cast<uint32_t>(tag & 7);
        uint64_t v = 0;
        if (wire == 0) {
            r.read_varint(v);
            if (field == 1) net.inputFormat = static_cast<int>(v);
            else if (field == 3) net.networkFormat = static_cast<int>(v);
            else if (field == 4) net.policyFormat = static_cast<int>(v);
            else if (field == 5) net.valueFormat = static_cast<int>(v);
            else if (field == 7) net.defaultActivation = (v == 1) ? 2 : 1; // proto: 0=RELU, 1=MISH -> backend: 1=RELU, 2=MISH
        } else {
            if (!r.skip_field(wire)) break;
        }
    }
}

void parse_format(const uint8_t* data, size_t size, PbNet& net) {
    PbReader r(data, size);
    while (!r.eof()) {
        uint64_t tag = 0;
        if (!r.read_varint(tag)) break;
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wire  = static_cast<uint32_t>(tag & 7);
        if (field == 1 && wire == 0) {
            uint64_t v = 0;
            r.read_varint(v);
            net.encoding = static_cast<int>(v);
        } else if (field == 2 && wire == 2) {
            const uint8_t* sub = nullptr;
            size_t subLen = 0;
            r.read_bytes(sub, subLen);
            parse_network_format(sub, subLen, net);
        } else {
            if (!r.skip_field(wire)) break;
        }
    }
}

void parse_weights(const uint8_t* data, size_t size, PbNet& net) {
    PbReader r(data, size);
    while (!r.eof()) {
        uint64_t tag = 0;
        if (!r.read_varint(tag)) break;
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wire  = static_cast<uint32_t>(tag & 7);
        if (wire == 2) {
            const uint8_t* sub = nullptr;
            size_t subLen = 0;
            r.read_bytes(sub, subLen);
            switch (field) {
                case 1:  net.input = parse_conv_block(sub, subLen, net.encoding); break;
                case 2:  net.residuals.push_back(parse_residual(sub, subLen, net.encoding)); break;
                case 3:  net.policy = parse_conv_block(sub, subLen, net.encoding); break;
                case 4:  net.ipPolW = parse_layer(sub, subLen, net.encoding); break;
                case 5:  net.ipPolB = parse_layer(sub, subLen, net.encoding); break;
                case 6:  net.value = parse_conv_block(sub, subLen, net.encoding); break;
                case 7:  net.ip1ValW = parse_layer(sub, subLen, net.encoding); break;
                case 8:  net.ip1ValB = parse_layer(sub, subLen, net.encoding); break;
                case 9:  net.ip2ValW = parse_layer(sub, subLen, net.encoding); break;
                case 10: net.ip2ValB = parse_layer(sub, subLen, net.encoding); break;
                case 11: net.policy1 = parse_conv_block(sub, subLen, net.encoding); break;
                case 17: net.ip2PolW = parse_layer(sub, subLen, net.encoding); break;
                case 18: net.ip2PolB = parse_layer(sub, subLen, net.encoding); break;
                case 19: net.ip3PolW = parse_layer(sub, subLen, net.encoding); break;
                case 20: net.ip3PolB = parse_layer(sub, subLen, net.encoding); break;
                case 21: net.hasEncoder = true; break;
                case 22: net.ip4PolW = parse_layer(sub, subLen, net.encoding); break;
                case 23: net.hasEncoder = true; break;
                default: break;
            }
        } else {
            if (!r.skip_field(wire)) break;
        }
    }
}

bool decompress_gzip_if_needed(const std::vector<uint8_t>& raw, std::vector<uint8_t>& out, std::string& errMsg) {
    if (raw.size() >= 10 && raw[0] == 0x1F && raw[1] == 0x8B && raw[2] == 0x08) {
        uint8_t flg = raw[3];
        size_t pos = 10;
        if (flg & 0x04) { // FEXTRA
            if (pos + 2 > raw.size()) { errMsg = "Truncated gzip FEXTRA"; return false; }
            uint16_t xlen = uint16_t(raw[pos]) | (uint16_t(raw[pos + 1]) << 8);
            pos += 2 + xlen;
        }
        if (flg & 0x08) { // FNAME
            while (pos < raw.size() && raw[pos] != 0) ++pos;
            ++pos;
        }
        if (flg & 0x10) { // FCOMMENT
            while (pos < raw.size() && raw[pos] != 0) ++pos;
            ++pos;
        }
        if (flg & 0x02) { // FHCRC
            pos += 2;
        }
        if (pos >= raw.size()) { errMsg = "Invalid gzip header"; return false; }

        size_t outLen = 0;
        void* decomp = tinfl_decompress_mem_to_heap(raw.data() + pos, raw.size() - pos, &outLen, 0);
        if (!decomp) {
            errMsg = "Gzip DEFLATE decompression failed";
            return false;
        }
        out.assign(static_cast<uint8_t*>(decomp), static_cast<uint8_t*>(decomp) + outLen);
        mz_free(decomp);
        return true;
    }
    out = raw;
    return true;
}

} // namespace

bool load_lc0_pb(const std::string& path, PbNet& outNet, std::string& errMsg) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        errMsg = "Cannot open file: " + path;
        return false;
    }
    size_t fsize = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(fsize);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), fsize)) {
        errMsg = "Failed to read file: " + path;
        return false;
    }

    std::vector<uint8_t> pbData;
    if (!decompress_gzip_if_needed(raw, pbData, errMsg)) {
        return false;
    }

    outNet = PbNet{};
    PbReader r(pbData.data(), pbData.size());
    uint32_t magic = 0;

    while (!r.eof()) {
        uint64_t tag = 0;
        if (!r.read_varint(tag)) break;
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint32_t wire  = static_cast<uint32_t>(tag & 7);

        if (field == 1 && wire == 5) {
            r.read_fixed32(magic);
        } else if (field == 4 && wire == 2) {
            const uint8_t* sub = nullptr;
            size_t subLen = 0;
            r.read_bytes(sub, subLen);
            parse_format(sub, subLen, outNet);
        } else if (field == 10 && wire == 2) {
            const uint8_t* sub = nullptr;
            size_t subLen = 0;
            r.read_bytes(sub, subLen);
            parse_weights(sub, subLen, outNet);
        } else {
            if (!r.skip_field(wire)) break;
        }
    }

    if (magic != 0x1c0 && outNet.residuals.empty()) {
        errMsg = "Invalid LC0 protobuf file (missing magic 0x1c0)";
        return false;
    }

    outNet.blocks = static_cast<int>(outNet.residuals.size());
    outNet.filters = static_cast<int>(outNet.input.biases.size());
    if (!outNet.residuals.empty() && outNet.residuals[0].hasSe) {
        outNet.seChannels = static_cast<int>(outNet.residuals[0].se.b1.size());
    }

    // Legacy networks without NetworkFormat default to CLASSICAL
    if (outNet.networkFormat == 0) {
        outNet.networkFormat = outNet.seChannels > 0 ? 2 : 1;
    }
    if (outNet.policyFormat == 0) outNet.policyFormat = 1;
    if (outNet.valueFormat == 0) outNet.valueFormat = 1;
    if (outNet.defaultActivation == 0) outNet.defaultActivation = 1;

    return true;
}

} // namespace axiom
