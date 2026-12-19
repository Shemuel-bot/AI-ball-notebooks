#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr unsigned width = 30, vocabulary = 1025, parts = 64;
constexpr uint16_t eos = 0, unknown = 1, bos = 1024;

#pragma pack(push, 1)
struct Record {
    uint64_t key;
    uint16_t target;
};
#pragma pack(pop)
static_assert(sizeof(Record) == 10);

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    std::ifstream tokens(argv[1], std::ios::binary | std::ios::ate);
    const size_t bytes = tokens.tellg();
    if (!tokens || bytes % sizeof(uint16_t)) throw std::runtime_error("Invalid corpus file");
    std::vector<uint16_t> corpus(bytes / sizeof(uint16_t));
    tokens.seekg(0);
    if (!tokens.read(reinterpret_cast<char*>(corpus.data()), bytes))
        throw std::runtime_error("Cannot read corpus tokens");

    std::ifstream table(argv[2], std::ios::binary);
    std::array<std::array<uint64_t, vocabulary>, width> direction{};
    if (!table.read(reinterpret_cast<char*>(direction.data()), sizeof(direction)))
        throw std::runtime_error("Cannot read direction table");

    std::array<FILE*, parts> outputs{};
    std::vector<std::vector<char>> buffers(parts, std::vector<char>(1U << 18));
    for (unsigned id = 0; id < parts; ++id) {
        const std::string name = std::string(argv[3]) + "/part_" + std::to_string(id) + ".bin";
        outputs[id] = std::fopen(name.c_str(), "wb");
        if (!outputs[id]) throw std::runtime_error("Cannot write a partition");
        std::setvbuf(outputs[id], buffers[id].data(), _IOFBF, buffers[id].size());
    }
    std::array<uint64_t, width> padding{};
    for (unsigned lag = width-1; lag > 0; --lag) {
        padding[lag-1] = padding[lag] + direction[lag][bos];
    }

    std::ofstream audit(std::string(argv[3]) + "/audit.tsv");
    if (!audit) throw std::runtime_error("Cannot write address audit");
    size_t beginning = 0, stories = 0, unknown_count = 0;
    for (size_t i = 0; i < corpus.size(); ++i) {
        const size_t within = i-beginning;
        const uint16_t target = corpus[i];
        if (target >= bos) throw std::runtime_error("Invalid token ID");
        if (target == unknown) {
            ++unknown_count;
        } else {
            const uint16_t last = within ? corpus[i-1] : bos;
            const size_t recent = within ? std::min(within-1, size_t(width-1)) : 0;
            uint64_t key = last + padding[recent];
            for (size_t lag = 1; lag <= recent; ++lag) {
                key += direction[lag][corpus[i-1-lag]];
            }
            if (i % 131071 == 0) audit << i << '\t' << key << '\n';
            const Record record{key, target};
            if (std::fwrite(&record, sizeof(record), 1, outputs[last & (parts-1)]) != 1)
                throw std::runtime_error("Unable to write routed target");
        }
        if (target == eos) {
            ++stories;
            beginning = i+1;
        }
    }
    if (beginning != corpus.size()) throw std::runtime_error("The corpus ends without EOS");
    for (auto f : outputs) {
        if (std::fclose(f) != 0) throw std::runtime_error("Unable to close partition");
    }
    std::cout << "{\"stories\":" << stories << ",\"targets\":" << corpus.size()
              << ",\"unknown\":" << unknown_count << "}\n";
}
