#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace proofline::transformation {

using PrimalId = std::int64_t;
using PrimalShape = std::vector<std::int64_t>;

[[nodiscard]] std::string primal_value_id(PrimalId id);
[[nodiscard]] std::int64_t primal_size_bytes(double bytes);

struct ProducerProfile {
    std::string kernel;
    std::string backend;
    bool mandatory{}, cheap{};
    double work{}, rate{};
};

struct PrimalCandidate {
    std::string tensor_id;
    std::string producer_kernel;
    std::vector<std::string> consumer_bwd_kernels;
    PrimalShape shape;
    std::int64_t bytes{};
    bool is_mandatory{}, is_cheap{};
    std::string producer_backend;
    double recompute_w{}, recompute_f{};
    std::optional<std::string> decision_fixed;
    double score_matrix_bytes{};
    bool is_internal{};
    std::optional<std::size_t> owner_fk_idx;
    std::optional<PrimalId> dag_pid;
    std::optional<std::string> custom_reason;
};

struct PrimalRead {
    std::string consumer, label;
    PrimalShape shape;
    double bytes{};
};

struct PrimalWrite {
    std::size_t kernel;
    std::string label;
    PrimalShape shape;
    double bytes;
};

// Operand occurrences (including repeats) drive the local adjoint. Ordinary DAG
// edges lose operand position, and cannot distinguish x / 2 from 2 / x.
struct PrimalOperand {
    std::optional<PrimalId> parent;
    std::optional<PrimalId> root;
    bool parameter{}, buffer{}, differentiable{true}, carries_grad{true};
    PrimalShape shape;
    double bytes{};
};

struct ExternalPrimal {
    std::string tensor_id;
    std::optional<PrimalId> root;
    bool buffer{};
    PrimalShape shape;
    double bytes{};
    std::string label;
};

struct PrimalOperation {
    PrimalId id{};
    std::string name, kind;
    std::vector<PrimalId> parents;
    std::vector<PrimalOperand> operands;
    std::vector<ExternalPrimal> external;
    PrimalShape output;
    double work{}, parameter_work{}, output_bytes{}, primary_bytes{};
    std::optional<std::size_t> producer;
    bool externalized{}, invariant{}, triangular{}, expansion{};
    bool need_dx{}, need_dw{}, parameter_grad{};
    bool inplace{}, host_sync{}, impure{}, custom{}, allow_replay{};
    std::optional<bool> weight_grad;
    double products{1};
    std::int64_t inner{1};
    std::size_t tensor_inputs{};
    std::optional<int> constant_operand;
    bool scalar_numerator{}, trivial_power{};
    bool batch_training{true};
    std::optional<bool> batch_weight_grad;
    double running_mean_bytes{}, running_variance_bytes{};
    PrimalShape running_shape;
    bool dropout_mask{};
    PrimalShape auxiliary_shape;
    double auxiliary_bytes{};
    bool fft{}, depthwise{};
    std::vector<std::pair<PrimalId, double>> parameters;
    double fallback_parameters{};
    std::string display_name;
};

struct PrimalPlan {
    std::vector<PrimalOperation> operations;
    std::vector<PrimalCandidate> candidates;
    std::unordered_map<PrimalId, ProducerProfile> producers;
    std::vector<PrimalRead> reads;
    std::vector<PrimalWrite> writes;
};

struct AuxiliarySave {
    std::string tensor_id;
    PrimalShape shape;
    double bytes;
    std::string reason;
};

struct AdjointRequirements {
    std::vector<std::size_t> activations;
    std::vector<std::size_t> buffers;
    bool output{};
    std::optional<AuxiliarySave> extra;
};

[[nodiscard]] bool recomputable(const PrimalOperation& op);
[[nodiscard]] bool requires_input_for_dw(const PrimalOperation& op);
[[nodiscard]] bool requires_parameter_for_dw(const PrimalOperation& op);
[[nodiscard]] AdjointRequirements
adjoint_requirements(const PrimalOperation& op, bool dx, bool dw, bool materialized = false);

struct AttentionPrimals {
    PrimalId anchor{};
    std::int64_t batch{1}, heads{}, batch_heads{}, queries{}, keys{}, value_width{};
    PrimalShape output;
    bool dropout{}, has_lse{}, native{}, causal{};
};

struct PrimalKernel {
    std::string id, backend;
    double work{};
    std::vector<PrimalId> members, live;
    std::string dx, dw, prep;
    std::optional<AttentionPrimals> attention;
};

struct PrimalRates {
    double element_bytes, alu, tensor;
};

[[nodiscard]] PrimalPlan collect_primals(
    std::vector<PrimalOperation> operations,
    std::span<const PrimalKernel> kernels,
    PrimalRates rates
);
} // namespace proofline::transformation
