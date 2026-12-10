#include "bitboard.hpp"
#include "lc0_encoder.hpp"
#include "perft.hpp"
#include "position.hpp"
#include "uci.hpp"
#include "zobrist.hpp"
#include <chrono>
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    axiom::Bitboards::init();
    axiom::Zobrist::init();
    axiom::Lc0Encoder::init();

    if (argc >= 3 && std::string(argv[1]) == "perft") {
        int depth = 0;
        try {
            depth = std::stoi(argv[2]);
        } catch (const std::exception& e) {
            std::cerr << "Invalid perft depth: " << e.what() << std::endl;
            return 1;
        }
        if (depth < 0 || depth > 7) {
            std::cerr << "Invalid perft depth (expected 0..7)\n";
            return 1;
        }
        std::string fen = (argc >= 4)
            ? argv[3]
            : "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

        axiom::Position pos;
        axiom::StateInfo st;
        try {
            pos.set(fen, &st);
        } catch (const std::exception& e) {
            std::cerr << "Invalid FEN: " << e.what() << std::endl;
            return 1;
        }

        auto t0 = std::chrono::steady_clock::now();
        uint64_t nodes = axiom::perft_divide(pos, depth);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double nps = (ms > 0.0) ? (nodes / (ms / 1000.0)) : 0.0;
        std::cout << "Time: " << ms << " ms (" << static_cast<uint64_t>(nps) << " NPS)\n";
        return 0;
    }

    axiom::UciEngine engine;
    engine.loop();
    return 0;
}
