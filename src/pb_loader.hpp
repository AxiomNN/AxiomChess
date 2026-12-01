#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace axiom {

struct PbConvBlock {
    std::vector<float> weights; // [outC * inC * kH * kW] (folded with BN if present)
    std::vector<float> biases;  // [outC]
    bool hasBn{false};
};

struct PbSEUnit {
    PbConvBlock unused; // placeholder
    std::vector<float> w1;
    std::vector<float> b1;
    std::vector<float> w2;
    std::vector<float> b2;
};

struct PbResidual {
    PbConvBlock conv1;
    PbConvBlock conv2;
    PbSEUnit se;
    bool hasSe{false};
};

struct PbNet {
    int blocks{0};
    int filters{0};
    int seChannels{0};
    int encoding{1};        // 1 = LINEAR16, 2 = FLOAT16
    int inputFormat{1};     // 1 = CLASSICAL_112, 2 = CASTLING_PLANE, 3..5 = CANONICALIZATION
    int networkFormat{0};   // 1 = CLASSICAL, 2 = SE, 3 = CLASSICAL_WITH_HEADFORMAT, 4 = SE_WITH_HEADFORMAT, 5+ = ATTENTIONBODY
    int policyFormat{1};    // 1 = CLASSICAL, 2 = CONVOLUTION, 3 = ATTENTION
    int valueFormat{1};     // 1 = CLASSICAL, 2 = WDL
    int defaultActivation{1}; // 1 = RELU, 2 = MISH
    bool hasEncoder{false}; // true if Transformer body / pol_encoder layers are present

    PbConvBlock input;
    std::vector<PbResidual> residuals;

    // Policy Head (Classical / Convolution)
    PbConvBlock policy1;
    PbConvBlock policy;
    std::vector<float> ipPolW;
    std::vector<float> ipPolB;

    // Value Head
    PbConvBlock value;
    std::vector<float> ip1ValW;
    std::vector<float> ip1ValB;
    std::vector<float> ip2ValW;
    std::vector<float> ip2ValB;

    // Attention Policy (policyFormat == 3)
    // Reuses ipPolW / ipPolB (fields 4, 5) for embedding layer
    std::vector<float> ip2PolW; // field 17: wq
    std::vector<float> ip2PolB; // field 18: wq bias
    std::vector<float> ip3PolW; // field 19: wk
    std::vector<float> ip3PolB; // field 20: wk bias
    std::vector<float> ip4PolW; // field 22: ppo (4 channels, no bias)

    bool is_supported_classical_or_se_resnet() const {
        if (inputFormat > 1 || networkFormat > 4 || hasEncoder) return false;
        bool okPol = (policyFormat == 1) ||
                     (policyFormat == 3 && !ipPolW.empty() && !ip2PolW.empty() &&
                      !ip3PolW.empty() && !ip4PolW.empty());
        return blocks > 0 && filters > 0 && okPol &&
               (valueFormat == 1 || valueFormat == 2);
    }
};

// Loads an LC0 .pb or .pb.gz (or extensionless gzipped pb) file into PbNet.
bool load_lc0_pb(const std::string& path, PbNet& outNet, std::string& errMsg);

} // namespace axiom
