#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr uint16_t EOS = 50256, V = 4096, BOS = V;
constexpr uint64_t BASE = 1315423911;
constexpr size_t BUFFER_WORDS = 1 << 20;
constexpr int LAG_50 = 150, LAG_100 = 200;

uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

template<class T>
void write_array(std::ostream& out, const std::vector<T>& data) {
    if (!out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T))) {
        throw std::runtime_error("Model write failed");
    }
}

struct Audit {
    uint64_t stories = 0;
    uint64_t targets = 0;
};

template<class Callback>
Audit process_shards(int order, const std::vector<uint16_t>& map, char** filenames,
                     const char* stage, Callback observe) {
    const bool lagged = order == LAG_50 || order == LAG_100;
    const int window = lagged ? order - 100 : order;
    std::vector<uint16_t> buffer(BUFFER_WORDS), history(window, BOS + 1);
    uint64_t power = 1, padded = 0;
    for (int j = 0; j < window; ++j) {
        power *= BASE;
        padded = padded * BASE + BOS + 1;
    }
    Audit audit;
    for (int shard = 0; shard < 4; ++shard) {
        std::ifstream in(filenames[shard], std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open shard");
        uint64_t h = padded;
        int head = 0, seen = 0;
        std::fill(history.begin(), history.end(), BOS + 1);
        while (in.read(reinterpret_cast<char*>(buffer.data()), buffer.size() * sizeof(uint16_t))
               || in.gcount()) {
            if (in.gcount() % sizeof(uint16_t)) throw std::runtime_error("Truncated token");
            const size_t n = in.gcount() / sizeof(uint16_t);
            for (size_t i = 0; i < n; ++i) {
                const auto raw = buffer[i];
                if (raw > EOS) throw std::runtime_error("Invalid token");
                const auto token = map[raw];
                if (!lagged) {
                    if (window <= 50 || seen == window) observe(h, token);
                } else if (seen == window) {
                    // The oldest item is the token at the outer edge of the window.
                    const uint64_t sparse_key = (history[head] * BASE +
                        history[(head + window - 2) % window]) * BASE +
                        history[(head + window - 1) % window];
                    observe(sparse_key, token);
                }
                if (raw == EOS) {
                    ++audit.stories;
                    h = padded;
                    head = 0;
                    seen = 0;
                    std::fill(history.begin(), history.end(), BOS + 1);
                } else {
                    const uint16_t value = token + 1;
                    if (!lagged) h = h * BASE + value - history[head] * power;
                    history[head] = value;
                    if (++head == window) head = 0;
                    if (seen < window) ++seen;
                }
            }
            audit.targets += n;
        }
        if (in.bad()) throw std::runtime_error("Read failed");
        std::cout << "Context " << order << ", " << stage << ", shard " << shard + 1
                  << "/4" << std::endl;
    }
    return audit;
}

int main(int argc, char** argv) {
    // order, bucket exponent, top choices, minimum count, mapping, output prefix, four shards
    if (argc != 11) return 2;
    try {
        const auto started = std::chrono::steady_clock::now();
        const int order = std::stoi(argv[1]), bits = std::stoi(argv[2]), top = std::stoi(argv[3]);
        const uint32_t min_support = std::stoul(argv[4]);
        if ((order < 1 || (order > 100 && order != LAG_50 && order != LAG_100)) || bits < 0 || bits > 18 || top < 1 || top > V) {
            throw std::runtime_error("Invalid bank settings");
        }
        std::ifstream mapping(argv[5], std::ios::binary);
        std::vector<uint16_t> map(EOS + 1);
        if (!mapping.read(reinterpret_cast<char*>(map.data()), map.size() * sizeof(uint16_t))) {
            throw std::runtime_error("Truncated token map");
        }
        const std::string prefix = argv[6];
        const size_t buckets = order == 1 ? BOS + 1 : 1U << bits;
        const size_t mask = buckets - 1;
        std::vector<uint64_t> keys(buckets);
        std::vector<uint32_t> votes(buckets);
        auto bucket_of = [&](uint64_t key) -> size_t {
            return order == 1 ? key - 1 : mix(key) & mask;
        };
        Audit selected;
        if (order == 1) {
            for (size_t i = 0; i < buckets; ++i) keys[i] = i + 1, votes[i] = 1;
        } else {
            // Retain one context per bucket. The second pass emits only for exact key matches.
            selected = process_shards(order, map, argv + 7, "routing", [&](uint64_t h, uint16_t) {
                const auto row = bucket_of(h);
                if (votes[row] == 0) {
                    keys[row] = h;
                    votes[row] = 1;
                } else if (keys[row] == h) {
                    ++votes[row];
                } else {
                    --votes[row];
                }
            });
        }
        std::vector<uint32_t> counts(buckets * V);
        uint64_t matched = 0;
        const auto audit = process_shards(order, map, argv + 7, "counting", [&](uint64_t h, uint16_t token) {
            const auto row = bucket_of(h);
            if (keys[row] == h) {
                ++counts[row * V + token];
                ++matched;
            }
        });
        if (order != 1 && (selected.stories != audit.stories || selected.targets != audit.targets)) {
            throw std::runtime_error("Passes disagree");
        }

        std::vector<uint32_t> starts(1, 0);
        std::vector<uint16_t> tokens, weights, choices;
        choices.reserve(V);
        size_t active = 0;
        for (size_t row = 0; row < buckets; ++row) {
            const auto* cell = counts.data() + row * V;
            choices.clear();
            uint64_t total = 0;
            for (uint16_t token = 0; token < V; ++token) {
                const auto value = cell[token];
                total += value;
                if (token != 1 && value) choices.push_back(token);
            }
            if (total >= min_support && !choices.empty()) {
                auto better = [&](uint16_t a, uint16_t b) {
                    return cell[a] == cell[b] ? a < b : cell[a] > cell[b];
                };
                const auto keep = std::min(size_t(top), choices.size());
                std::partial_sort(choices.begin(), choices.begin() + keep, choices.end(), better);
                const auto reference = cell[choices.front()];
                auto push = [&](uint16_t token) {
                    if (cell[token] == 0) return;
                    tokens.push_back(token);
                    weights.push_back(std::max<uint64_t>(1, (65535ULL * cell[token] + reference / 2) / reference));
                };
                for (size_t i = 0; i < keep; ++i) push(choices[i]);
                // Keep an observed EOS even when it falls outside the top list.
                if (std::find(choices.begin(), choices.begin() + keep, 0) == choices.begin() + keep) push(0);
                ++active;
            } else {
                keys[row] = 0;
            }
            starts.push_back(tokens.size());
        }
        for (const auto& name : {"keys", "starts", "tokens", "weights"}) {
            std::ofstream out(prefix + "." + name, std::ios::binary);
            if (name == std::string("keys")) write_array(out, keys);
            else if (name == std::string("starts")) write_array(out, starts);
            else if (name == std::string("tokens")) write_array(out, tokens);
            else write_array(out, weights);
        }
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::cout << "COMPLETE " << order << ' ' << audit.stories << ' ' << audit.targets
                  << ' ' << matched << ' ' << active << ' ' << tokens.size() << ' ' << seconds << "\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
