#include "uci.hpp"
#include "movegen.hpp"
#include "perft.hpp"
#include "syzygy.hpp"
#include <algorithm>
#include <iostream>
#include <sstream>

namespace axiom {

namespace {
constexpr const char* STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
} // namespace

UciEngine::UciEngine() {
    history_.reserve(512);
    history_.emplace_back();
    pos_.set(STARTPOS_FEN, &history_.back());
    posHistory_.reserve(512);
}

Move UciEngine::parse_uci_move(const std::string& moveStr) const {
    MoveList list;
    generate_moves(pos_, list, LEGAL);
    for (Move m : list) {
        if (m.to_uci() == moveStr) {
            return m;
        }
    }
    return Move::none();
}

void UciEngine::handle_position(std::istringstream& is) {
    std::string token;
    std::string fen;

    is >> token;
    if (token == "startpos") {
        fen = STARTPOS_FEN;
        is >> token; // consume optional "moves"
    } else if (token == "fen") {
        while (is >> token && token != "moves") {
            if (!fen.empty()) fen += ' ';
            fen += token;
        }
    } else {
        return;
    }

    Position parsedPos;
    StateInfo parsedState;
    try {
        parsedPos.set(fen, &parsedState);
    } catch (const std::exception& e) {
        std::cout << "info string Invalid FEN: " << e.what() << std::endl;
        return;
    }

    history_.clear();
    posHistory_.clear();
    history_.push_back(parsedState);
    pos_ = parsedPos;
    pos_.relink_state(&history_.back());

    if (token == "moves") {
        while (is >> token) {
            Move m = parse_uci_move(token);
            if (!m.is_ok()) break;
            posHistory_.push_back(pos_);
            history_.emplace_back();
            pos_.do_move(m, history_.back());
        }
    }
}

void UciEngine::handle_go(std::istringstream& is) {
    SearchLimits limits;
    std::string token;

    while (is >> token) {
        if (token == "wtime")          is >> limits.time[WHITE];
        else if (token == "btime")     is >> limits.time[BLACK];
        else if (token == "winc")      is >> limits.inc[WHITE];
        else if (token == "binc")      is >> limits.inc[BLACK];
        else if (token == "movestogo") is >> limits.movestogo;
        else if (token == "movetime")  is >> limits.movetime;
        else if (token == "depth")     is >> limits.depth;
        else if (token == "nodes")     is >> limits.nodes;
        else if (token == "infinite")  limits.infinite = true;
        else if (token == "perft") {
            int d = 1;
            is >> d;
            perft_divide(pos_, d);
            return;
        }
    }

    searcher_.start_thinking(pos_, history_, posHistory_, limits);
}

void UciEngine::handle_setoption(std::istringstream& is) {
    std::string token, name, value;
    is >> token; // "name"
    while (is >> token && token != "value") {
        if (!name.empty()) name += ' ';
        name += token;
    }
    while (is >> token) {
        if (!value.empty()) value += ' ';
        value += token;
    }

    try {
    if (name == "Hash" && !value.empty()) {
        hashSizeMb_ = std::stoi(value);
        searcher_.set_hash_size(hashSizeMb_);
    } else if (name == "Threads" && !value.empty()) {
        threads_ = std::stoi(value);
        searcher_.set_threads(threads_);
    } else if (name == "MoveOverhead" && !value.empty()) {
        searcher_.set_move_overhead(std::stoi(value));
    } else if (name == "WeightsFile") {
        weightsFile_ = value;
        searcher_.set_weights_file(value);
    } else if (name == "SyzygyPath") {
        searcher_.stop();
        Syzygy::init(value);
    } else if (name == "Backend") {
        searcher_.set_backend(value);
    } else if (name == "InputFormat") {
        if (value == "auto") searcher_.set_input_format(0);
        else searcher_.set_input_format(std::stoi(value));
    } else if (name == "SearchMode") {
        if (value == "mcts") searcher_.set_search_mode(SearchMode::MCTS);
        else if (value == "mcts_extended") searcher_.set_search_mode(SearchMode::MCTS_EXTENDED);
        else searcher_.set_search_mode(SearchMode::HYBRID_MCTS);
    } else if (name == "Atc_MaxReplies") {
        atcCfg_.maxReplies = std::clamp(std::stoi(value), 1, 16);
        searcher_.set_atc_config(atcCfg_);
    } else if (name == "Atc_BetaCp") {
        atcCfg_.betaCp = static_cast<float>(std::clamp(std::stoi(value), 0, 300));
        searcher_.set_atc_config(atcCfg_);
    } else if (name == "Atc_TauSigCp") {
        atcCfg_.tauSigCp = static_cast<float>(std::clamp(std::stoi(value), 20, 400));
        searcher_.set_atc_config(atcCfg_);
    } else if (name == "Atc_HeatScaleCp") {
        atcCfg_.heatScaleCp = static_cast<float>(std::clamp(std::stoi(value), 50, 1000));
        searcher_.set_atc_config(atcCfg_);
    } else if (name == "Atc_TauOrCp") {
        atcCfg_.tauOrCp = static_cast<float>(std::clamp(std::stoi(value), 20, 400));
        searcher_.set_atc_config(atcCfg_);
    } else if (name == "HybridQWeight") {
        const float w = static_cast<float>(std::clamp(std::stoi(value), 0, 35)) / 100.0f;
        searcher_.set_hybrid_q_weight(w);
    } else if (name == "RootProofThreads") {
        rootCfg_.proofThreads = std::clamp(std::stoi(value), 1, 8);
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "RootProofNnEval") {
        rootCfg_.useNnEval = !(value == "off" || value == "0" || value == "false");
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "RootProof") {
        if (value == "auto")      searcher_.set_root_proof_mode(RootProofMode::Auto);
        else if (value == "on")   searcher_.set_root_proof_mode(RootProofMode::On);
        else                      searcher_.set_root_proof_mode(RootProofMode::Off);
    } else if (name == "RootProofDepth") {
        rootCfg_.depth = std::clamp(std::stoi(value), 0, 16);
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "RootProofCandidates") {
        rootCfg_.candidates = std::clamp(std::stoi(value), 0, 32);
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "RootProofMs") {
        rootCfg_.maxMs = std::clamp(std::stoi(value), 0, 2000);
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "RootAttackPrior") {
        rootCfg_.attackPrior = static_cast<float>(std::clamp(std::stoi(value), 0, 100)) / 100.0f;
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "RootProofWeight") {
        rootCfg_.proofWeight = static_cast<float>(std::clamp(std::stoi(value), 0, 300)) / 100.0f;
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "RootProofQBonus") {
        rootCfg_.proofQBonus = static_cast<float>(std::clamp(std::stoi(value), 0, 300)) / 100.0f;
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "RootProofPseudoVisits") {
        rootCfg_.proofPseudoVisits = std::clamp(std::stoi(value), 0, 200);
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "RootProofFloor") {
        rootCfg_.proofFloor = static_cast<float>(std::clamp(std::stoi(value), 0, 800)) / 100.0f;
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "RootProofDebug") {
        rootCfg_.debug = !(value == "off" || value == "0" || value == "false");
        searcher_.set_root_proof_config(rootCfg_);
    } else if (name == "TreeReuse") {
        searcher_.set_tree_reuse(!(value == "off" || value == "0" || value == "false"));
    } else {
        struct AtcFloatParam {
            const char* name;
            float AtcConfig::* field;
            int maxVal;
        };
        static constexpr AtcFloatParam kAtcParams[] = {
            { "Atc_AlphaPolicy", &AtcConfig::alphaPolicy, 200 },
            { "Atc_ClipLogit",   &AtcConfig::clipLogit,   500 },
            { "Atc_KappaMax",    &AtcConfig::kappaMax,    35  },
        };
        for (const auto& p : kAtcParams) {
            if (name == p.name) {
                int v = std::clamp(std::stoi(value), 0, p.maxVal);
                atcCfg_.*(p.field) = static_cast<float>(v) / 100.0f;
                searcher_.set_atc_config(atcCfg_);
                break;
            }
        }
    }
    } catch (const std::exception& e) {
        std::cout << "info string Invalid value for option '"
                  << name << "': " << e.what() << std::endl;
    }
}

void UciEngine::loop() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        std::string cmd;
        if (!(is >> cmd)) continue;

        if (cmd == "uci") {
            std::cout << "id name AxiomChess 1.0.2\n"
                      << "id author AxiomChess\n"
                      << "option name Hash type spin default 16 min 1 max 1024\n"
                      << "option name Threads type spin default 4 min 1 max 64\n"
                      << "option name MoveOverhead type spin default 50 min 0 max 1000\n"
                      << "option name WeightsFile type string default \n"
                      << "option name SyzygyPath type string default \n"
                      << "option name Backend type combo default cuda var cuda var cpu var directml var heuristic\n"
                      << "option name InputFormat type combo default auto var auto var 1 var 2 var 3 var 4 var 5\n"
                      << "option name SearchMode type combo default hybrid_mcts var hybrid_mcts var mcts var mcts_extended\n"
                      << "option name Atc_MaxReplies type spin default 8 min 1 max 16\n"
                      << "option name Atc_AlphaPolicy type spin default 30 min 0 max 200\n"
                      << "option name Atc_BetaCp type spin default 50 min 0 max 300\n"
                      << "option name Atc_TauSigCp type spin default 100 min 20 max 400\n"
                      << "option name Atc_ClipLogit type spin default 200 min 0 max 500\n"
                      << "option name Atc_HeatScaleCp type spin default 300 min 50 max 1000\n"
                      << "option name Atc_KappaMax type spin default 20 min 0 max 35\n"
                      << "option name Atc_TauOrCp type spin default 150 min 20 max 400\n"
                      << "option name HybridQWeight type spin default 35 min 0 max 35\n"
                      << "option name RootProof type combo default auto var auto var on var off\n"
                      << "option name RootProofThreads type spin default 4 min 1 max 8\n"
                      << "option name RootProofNnEval type combo default on var on var off\n"
                      << "option name RootProofDepth type spin default 12 min 0 max 16\n"
                      << "option name RootProofCandidates type spin default 32 min 0 max 32\n"
                      << "option name RootProofMs type spin default 2000 min 0 max 2000\n"
                      << "option name RootAttackPrior type spin default 10 min 0 max 100\n"
                      << "option name RootProofWeight type spin default 20 min 0 max 300\n"
                      << "option name RootProofQBonus type spin default 100 min 0 max 300\n"
                      << "option name RootProofPseudoVisits type spin default 20 min 0 max 200\n"
                      << "option name RootProofFloor type spin default 400 min 0 max 800\n"
                      << "option name RootProofDebug type combo default off var off var on\n"
                      << "option name TreeReuse type combo default on var on var off\n"
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            handle_setoption(is);
        } else if (cmd == "ucinewgame") {
            searcher_.stop();
            searcher_.clear_cache();
            history_.clear();
            posHistory_.clear();
            history_.emplace_back();
            pos_.set(STARTPOS_FEN, &history_.back());
        } else if (cmd == "position") {
            searcher_.stop();
            handle_position(is);
        } else if (cmd == "go") {
            handle_go(is);
        } else if (cmd == "stop") {
            searcher_.stop();
        } else if (cmd == "d") {
            std::cout << "FEN: " << pos_.fen() << "\nKey: 0x" << std::hex << pos_.key() << std::dec << std::endl;
        } else if (cmd == "eval") {
            searcher_.debug_eval(pos_, posHistory_);
        } else if (cmd == "quit") {
            searcher_.stop();
            break;
        }
    }
}

} // namespace axiom
