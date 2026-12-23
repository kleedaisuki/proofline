#pragma once

#include "proofline/semantics/region.hpp"
#include "proofline/transformation/primals.hpp"

#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace proofline::transformation {

enum class RetentionPolicy { StoreAll, Cheap, Auto };
enum class RetentionDecision { Save, Recompute, Compact };
enum class RetentionReason {
    Mandatory,
    Compact,
    StoreAll,
    CheapRemat,
    HeavySave,
    AutoRemat,
    AutoSave,
    Uneconomical,
    Impure,
    Anchor,
    RequiredAnchor,
    Demotion
};

struct RetentionBudget {
    RetentionPolicy policy;
    std::optional<double> memory_bytes;
    double bandwidth, tensor_rate, alu_rate;
    double element_bytes{1};
};

struct ReplayInput {
    std::string tensor_id;
    std::vector<std::int64_t> shape;
    double bytes{};
    bool buffer{};
    std::string label;
};

struct ReplayOp {
    semantics::Id id;
    std::vector<semantics::Id> parents;
    std::string name;
    bool heavy{}, gemm{}, tc{};
    double work{}, bytes{};
    std::vector<std::int64_t> shape;
    std::vector<std::pair<semantics::Id, double>> parameters;
    double fallback_parameters{};
    std::vector<ReplayInput> inputs;
    std::optional<std::size_t> owner;
    bool cached{}, replayable{}, internal{};
};

struct ReplayWeights {
    std::unordered_map<semantics::Id, double> roots;
    double bytes{};
    void bind(const ReplayOp& op);
};

struct ReplayClosure {
    bool ok{true};
    std::vector<semantics::Id> ops;
    std::vector<PrimalCandidate> anchors;
    std::vector<std::string> buf_labels;
    double buf_bytes{}, param_bytes{}, work{}, rate{};
};

struct Retained {
    // Consumers here are direct readers. Replay scheduling attaches any
    // extra readers once it has assigned work to actual backward kernels.
    PrimalCandidate candidate;
    RetentionDecision decision{};
    RetentionReason reason{};
    double work{}, rate{}, remat_us{}, decision_us{}, read_write_us{}, alternative_us{};
    std::int64_t saved_bytes{}, freed_bytes{};
    std::string anchor_for;
};

class RetentionPlan {
public:
    RetentionPlan(const PrimalPlan& primals, const RetentionBudget& budget);
    RetentionPlan(
        std::vector<ReplayOp> operations,
        const PrimalPlan& primals,
        const RetentionBudget& budget
    );

    [[nodiscard]] const ReplayOp&
    at(semantics::Id id) const {
        return operations_.at(id);
    }

    [[nodiscard]] ReplayClosure closure(semantics::Id id) const;
    std::vector<Retained> entries;
    bool exceeded{};

private:
    void compare_direct_reads();
    void materialize(
        std::vector<std::vector<std::string>>& readers,
        const std::unordered_set<semantics::Id>* affected = nullptr
    );
    std::unordered_map<semantics::Id, ReplayOp> operations_;
    std::unordered_map<semantics::Id, ProducerProfile> producers_;
    std::unordered_map<std::string, std::size_t> index_;
    RetentionBudget budget_;
};
} // namespace proofline::transformation
