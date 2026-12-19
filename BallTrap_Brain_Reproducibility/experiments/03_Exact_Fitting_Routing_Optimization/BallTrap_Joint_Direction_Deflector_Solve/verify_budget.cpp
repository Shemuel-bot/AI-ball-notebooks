// Independent verifier: exhaust the finite direction domain and compute
// exact budget frontiers on the fallback trees induced by each assignment.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>

constexpr int max_budget = 8, impossible = -1000000;
using Scores = std::array<int, max_budget+1>;
constexpr std::array<unsigned,5> shifts{11,21,31,32,33};

Scores empty_scores() {
    Scores result;
    result.fill(impossible);
    return result;
}

Scores combine(const Scores& a, const Scores& b) {
    auto result = empty_scores();
    for (int i = 0; i <= max_budget; ++i) {
        if (a[i] == impossible) continue;
        for (int j = 0; j+i <= max_budget; ++j) {
            if (b[j] != impossible) result[i+j] = std::max(result[i+j], a[i]+b[j]);
        }
    }
    return result;
}

struct Node {
    std::map<uint64_t, std::unique_ptr<Node>> children;
    std::map<int,int> counts;
    std::set<int> labels;
    std::unordered_map<int,Scores> futures;
    Scores emitted = empty_scores();
    bool emission_ready = false;

    void collect_labels() {
        for (const auto& [label,_] : counts) labels.insert(label);
        for (auto& [_,child] : children) {
            child->collect_labels();
            labels.insert(child->labels.begin(),child->labels.end());
        }
    }

    Scores pass(int label) {
        auto result = empty_scores();
        const auto row = counts.find(label);
        result[0] = row == counts.end() ? 0 : row->second;
        for (auto& [_,child] : children) result = combine(result,child->best(label));
        return result;
    }

    Scores best(int inherited) {
        if (!labels.count(inherited)) inherited = -1;
        if (const auto row = futures.find(inherited); row != futures.end()) return row->second;
        auto result = pass(inherited);
        if (!emission_ready) {
            for (int token : labels) {
                auto scores = pass(token);
                for (int k = 1; k <= max_budget; ++k) {
                    emitted[k] = std::max(emitted[k],scores[k-1]);
                }
            }
            emission_ready = true;
        }
        for (int k = 0; k <= max_budget; ++k) result[k] = std::max(result[k],emitted[k]);
        futures[inherited] = result;
        return result;
    }
};

struct Row { uint64_t short_key; int low, high, label; };

int value(int code, unsigned assignment) {
    if (code == -1 || code == -2) return -1-code;
    return (assignment >> code) & 1;
}

int main() {
    unsigned variables, root_size, rows;
    if (!(std::cin >> variables >> root_size >> rows) || variables > 16)
        throw std::runtime_error("Expected at most sixteen binary variables");
    std::vector<int> root_tokens(root_size);
    for (int& label : root_tokens) std::cin >> label;
    std::vector<Row> input(rows);
    for (auto& row : input) std::cin >> row.short_key >> row.low >> row.high >> row.label;
    auto envelope = empty_scores();
    for (unsigned assignment = 0; assignment < (1U<<variables); ++assignment) {
        Node anchor;
        for (const auto& row : input) {
            const uint64_t key = row.short_key | (uint64_t(value(row.low,assignment))<<31)
                                               | (uint64_t(value(row.high,assignment))<<32);
            Node* parent = &anchor;
            for (unsigned shift : shifts) {
                auto& child = parent->children[key & ((1ULL<<shift)-1)];
                if (!child) child = std::make_unique<Node>();
                parent = child.get();
            }
            ++parent->counts[row.label];
        }
        auto scores = empty_scores();
        scores[0] = 0;
        for (auto& [key,root] : anchor.children) {
            root->collect_labels();
            scores = combine(scores,root->pass(root_tokens.at(key)));
        }
        for (int k = 0; k <= max_budget; ++k) envelope[k]=std::max(envelope[k],scores[k]);
    }
    std::cout << "{\"direction_assignments\":" << (1U<<variables) << ",\"at_most_budget_scores\":[";
    for (int k=0; k<=max_budget; ++k) {
        if(k) std::cout << ',';
        if(k) envelope[k]=std::max(envelope[k],envelope[k-1]);
        std::cout << envelope[k];
    }
    std::cout << "]}\n";
}
