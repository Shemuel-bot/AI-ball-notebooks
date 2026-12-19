#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Level {
    const uint32_t* parent;
    const uint32_t* starts;
    const uint16_t* tokens;
    const double* votes;
    const double* backoff;
};

extern "C" void predict_sparse(
    const Level* levels, const double* base, uint32_t vocab,
    const uint8_t* depth, const uint32_t* ids, uint32_t queries, uint16_t* output
) {
    const auto global = static_cast<uint16_t>(std::max_element(base, base + vocab) - base);
    std::vector<double> contributions(vocab);
    std::vector<uint32_t> stamps(vocab, 0);
    std::vector<uint16_t> seen;
    seen.reserve(vocab);
    for (uint32_t query = 0; query < queries; ++query) {
        const uint32_t stamp = query + 1;
        seen.clear();
        uint32_t path[31] = {};
        auto group = ids[query];
        double weight = 1.0;
        for (int level = depth[query]; level > 0; --level) {
            const auto& data = levels[level];
            path[level] = group;
            for (uint32_t row = data.starts[group]; row < data.starts[group + 1]; ++row) {
                const auto token = data.tokens[row];
                if (stamps[token] != stamp) {
                    stamps[token] = stamp;
                    seen.push_back(token);
                    contributions[token] = 0.0;
                }
                contributions[token] += data.votes[row] * weight;
            }
            weight *= data.backoff[group];
            group = data.parent[group];
        }
        auto least = global;
        double highest = base[global] * weight;
        if (stamps[global] == stamp) highest += contributions[global];
        for (auto token : seen) {
            const double approx = base[token] * weight + contributions[token];
            if (approx > highest || (approx == highest && token < least)) {
                highest = approx;
                least = token;
            }
        }
        // Resolve floating-point ties using the original low-to-high calculation.
        const auto exact = [&](uint16_t token) {
            double value = base[token];
            for (int level = 1; level <= depth[query]; ++level) {
                const auto& data = levels[level];
                const auto node = path[level];
                const auto begin = data.tokens + data.starts[node];
                const auto end = data.tokens + data.starts[node + 1];
                const auto found = std::lower_bound(begin, end, token);
                value *= data.backoff[node];
                if (found != end && *found == token) value += data.votes[found - data.tokens];
            }
            return value;
        };
        auto selected = least;
        double best_exact = -1.0;
        const auto refine = [&](uint16_t token, double approx) {
            if (token == least || std::abs(highest - approx) > 1e-12) return;
            if (best_exact < 0) best_exact = exact(least);
            const double value = exact(token);
            if (value > best_exact || (value == best_exact && token < selected)) {
                selected = token;
                best_exact = value;
            }
        };
        if (stamps[global] != stamp) refine(global, base[global] * weight);
        for (auto token : seen) refine(token, (base[token] * weight + contributions[token]));
        output[query] = selected;
    }
}
