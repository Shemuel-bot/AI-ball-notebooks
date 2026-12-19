#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

constexpr int context_ids = 1025;
constexpr int labels = 1024;
constexpr int width = 30;
constexpr int choices = 3;

extern "C" void score_polynomial(
    const std::uint16_t* windows, int size, const std::uint16_t* targets, const float* bias,
    const float* coefficients, const std::int32_t* offsets, const std::uint16_t* phrase_labels,
    const float* phrases, const std::int32_t* candidate_slots, std::uint16_t* predictions,
    float* cuts, std::int8_t* gains, std::int32_t* phrase_ids
) {
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < size; ++row) {
        const auto* window = windows + row * width;
        float scores[labels];
        std::memcpy(scores, bias, sizeof(scores));
        for (int lag = 0; lag < width; ++lag) {
            const auto* weights = coefficients + (lag * context_ids + window[width - 1 - lag]) * labels;
            for (int label = 0; label < labels; ++label) {
                scores[label] += weights[label];
            }
        }
        int phrase = window[width - 2] * context_ids + window[width - 1];
        const auto* slots = candidate_slots + phrase * choices;
        float candidate_base[choices];
        for (int k = 0; k < choices; ++k) {
            candidate_base[k] = slots[k] >= 0 ? scores[phrase_labels[slots[k]]] : 0.0f;
        }
        for (int slot = offsets[phrase]; slot < offsets[phrase + 1]; ++slot) {
            scores[phrase_labels[slot]] += phrases[slot];
        }
        int top = 0, runner = 1;
        if (scores[runner] > scores[top]) {
            std::swap(top, runner);
        }
        for (int label = 2; label < labels; ++label) {
            if (scores[label] > scores[top]) {
                runner = top;
                top = label;
            } else if (scores[label] > scores[runner]) {
                runner = label;
            }
        }
        predictions[row] = top;
        phrase_ids[row] = phrase;
        for (int k = 0; k < choices; ++k) {
            int col = row * choices + k;
            gains[col] = 0;
            if (slots[k] < 0) {
                continue;
            }
            int candidate = phrase_labels[slots[k]];
            int alternative = candidate == top ? runner : top;
            cuts[col] = scores[alternative] - candidate_base[k];
            gains[col] = static_cast<int>(targets[row] == candidate)
                       - static_cast<int>(targets[row] == alternative);
        }
    }
}

extern "C" void choose_polynomial_updates(
    int groups, const std::int64_t* starts, const std::int64_t* order,
    const float* cuts, const std::int8_t* gains, const std::int32_t* candidate_slots,
    const float* weights, const std::uint16_t* predictions, const std::uint16_t* targets,
    float* new_weights, std::int64_t* estimated_gains
) {
    #pragma omp parallel for schedule(dynamic, 128)
    for (int phrase = 0; phrase < groups; ++phrase) {
        if (starts[phrase] == starts[phrase+1]) {
            continue;
        }
        int before = 0;
        for (auto i = starts[phrase]; i < starts[phrase+1]; ++i) {
            before += predictions[order[i]] == targets[order[i]];
        }
        int best_gain = 0, best_slot = -1;
        float best_weight = 0.0f;
        std::vector<std::pair<float, int>> changes;
        for (int k = 0; k < choices; ++k) {
            int slot = candidate_slots[phrase * choices + k];
            if (slot < 0) {
                continue;
            }
            changes.clear();
            for (auto i = starts[phrase]; i < starts[phrase+1]; ++i) {
                auto row = order[i] * choices + k;
                if (gains[row]) {
                    changes.emplace_back(cuts[row], gains[row]);
                }
            }
            if (changes.empty()) {
                continue;
            }
            std::sort(changes.begin(), changes.end());
            int gain = -before;
            // At a sufficiently low coefficient, only the competing token can score.
            for (const auto& change : changes) {
                gain += change.second < 0;
            }
            // Rows with zero gain can contribute equally under either choice.
            // Recover those contributions from their known winner.
            for (auto i = starts[phrase]; i < starts[phrase+1]; ++i) {
                auto row = order[i];
                if (gains[row * choices + k] == 0) {
                    gain += predictions[row] == targets[row];
                }
            }
            if (gain > best_gain) {
                best_gain = gain;
                best_slot = slot;
                best_weight = changes.front().first - 1.0f;
            }
            for (std::size_t i = 0; i < changes.size();) {
                float cut = changes[i].first;
                do {
                    gain += changes[i++].second;
                } while (i < changes.size() && changes[i].first == cut);
                if (gain <= best_gain) {
                    continue;
                }
                float next = i < changes.size() ? changes[i].first : cut + 2.0f;
                float mid = cut + (next - cut) / 2.0f;
                if (mid > cut && mid < next) {
                    best_gain = gain;
                    best_slot = slot;
                    best_weight = mid;
                }
            }
        }
        if (best_slot >= 0 && best_weight != weights[best_slot]) {
            new_weights[best_slot] = best_weight;
            estimated_gains[phrase] = best_gain;
        }
    }
}
