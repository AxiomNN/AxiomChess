#pragma once

#include "position.hpp"
#include "search.hpp"
#include <string>
#include <vector>

namespace axiom {

class UciEngine {
public:
    UciEngine();
    void loop();

private:
    void handle_position(std::istringstream& is);
    void handle_go(std::istringstream& is);
    void handle_setoption(std::istringstream& is);
    Move parse_uci_move(const std::string& moveStr) const;

    Position pos_;
    std::vector<StateInfo> history_;
    std::vector<Position> posHistory_;
    Searcher searcher_;

    int hashSizeMb_{16};
    int threads_{4};
    std::string weightsFile_;
    AtcConfig atcCfg_{};
    RootTactics::Config rootCfg_{};
};

} // namespace axiom
