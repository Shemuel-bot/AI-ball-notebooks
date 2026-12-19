#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr uint16_t EOS = 50256;
constexpr uint16_t V = 2048;
constexpr uint16_t BOS = V;
constexpr uint16_t BUCKETS = 256;
constexpr size_t BLOCK = 1 << 20;

template<class T> void read_exact(std::ifstream &in, std::vector<T> &data) {
    if (!in.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(T))) {
        throw std::runtime_error("Could not read the routing parameters");
    }
}

int main(int argc, char **argv) {
    if (argc != 8) {
        std::cerr << "Usage: fit_counts ORDER ROUTING OUTPUT SHARD0 SHARD1 SHARD2 SHARD3\n";
        return 2;
    }
    try {
        const int order = std::stoi(argv[1]);
        if (order < 1 || order > 3) throw std::runtime_error("Order must be 1, 2, or 3");
        const size_t width = order == 1 ? 1 : BUCKETS;
        const size_t rows = (BOS + 1) * width;
        const uint64_t min_count = order == 1 ? 1 : (order == 2 ? 4 : 12);
        auto start = std::chrono::steady_clock::now();
        auto elapsed = [&] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        };

        std::ifstream route(argv[2], std::ios::binary);
        std::vector<uint16_t> vocab(50257), d2(BOS + 1), d31(BOS + 1), d32(BOS + 1);
        read_exact(route, vocab);
        read_exact(route, d2);
        read_exact(route, d31);
        read_exact(route, d32);

        std::vector<uint32_t> counts(rows * V);
        std::vector<uint16_t> block(BLOCK);
        uint64_t all_targets = 0, all_stories = 0;
        for (int i = 4; i < argc; ++i) {
            std::ifstream file(argv[i], std::ios::binary);
            if (!file) throw std::runtime_error("Could not open a tokenized shard");
            uint16_t last = BOS, previous = BOS, older = BOS;
            uint64_t targets = 0, stories = 0;
            while (file.read(reinterpret_cast<char *>(block.data()), block.size() * sizeof(uint16_t))
                   || file.gcount()) {
                if (file.gcount() % sizeof(uint16_t)) throw std::runtime_error("Truncated token ID");
                const size_t size = file.gcount() / sizeof(uint16_t);
                for (size_t j = 0; j < size; ++j) {
                    const uint16_t raw = block[j];
                    if (raw > EOS) throw std::runtime_error("Invalid token ID");
                    const uint16_t target = vocab[raw];
                    size_t address = size_t(last) * width;
                    if (order == 2) address += d2[previous];
                    if (order == 3) address += (d31[previous] + d32[older]) & (BUCKETS - 1);
                    ++counts[address * V + target];
                    if (raw == EOS) {
                        ++stories;
                        last = previous = older = BOS;
                    } else {
                        older = previous;
                        previous = last;
                        last = target;
                    }
                }
                targets += size;
            }
            if (file.bad()) throw std::runtime_error("Error reading a tokenized shard");
            all_stories += stories;
            all_targets += targets;
            std::cout << "Context " << order << ", shard " << i - 4 << ": " << stories
                      << " stories, " << targets << " targets, elapsed " << elapsed() << "s" << std::endl;
        }

        std::vector<int16_t> labels(rows, -1);
        size_t populated = 0;
        for (size_t row = 0; row < rows; ++row) {
            const uint32_t *values = counts.data() + row * V;
            uint16_t best = 0;
            uint64_t total = values[0];
            // Output 1 represents an out-of-vocabulary token. Let those counts
            // contribute to support, and emit the most frequent known token.
            for (uint16_t k = 1; k < V; ++k) {
                const auto support = values[k];
                total += support;
                if (k != 1 && support > values[best]) best = k;
            }
            if (total >= min_count && values[best] != 0) {
                labels[row] = best;
                ++populated;
            }
        }
        std::ofstream file(argv[3], std::ios::binary);
        if (!file.write(reinterpret_cast<const char *>(labels.data()), labels.size() * sizeof(int16_t))) {
            throw std::runtime_error("Could not write learned labels");
        }
        std::cout << "Order " << order << " complete: " << all_stories << " stories, " << all_targets
                  << " targets, " << populated << " emitting buckets, " << elapsed() << "s" << std::endl;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
