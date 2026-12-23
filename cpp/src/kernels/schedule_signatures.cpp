#include "proofline/kernels/schedule_signatures.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace proofline::kernels::signatures {
namespace {
using semantics::Id;
using semantics::Operation;
using Index = std::unordered_map<Id, const OperationFacts*>;

std::string
lowercase(std::string name) {
    for (char& c : name)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    return name;
}

std::vector<std::string>
epilogue(const semantics::Region& region, const OperationFacts& base, const Index& index) {
    // Exact names keep indexed writes such as scatter_add out of the chain.
    static constexpr std::string_view unary[] = {
        "add",
        "add_",
        "sub",
        "sub_",
        "mul",
        "mul_",
        "gelu",
        "silu",
        "relu",
        "relu_",
        "sigmoid",
        "tanh",
        "leaky_relu",
        "elu",
        "hardswish",
        "hardsigmoid",
        "clamp",
        "clamp_"
    };
    std::vector<std::string> result;
    if (base.bias)
        result.emplace_back("bias");
    const Operation* cursor = &region.at(base.id);
    for (int count = 0; count < 4 && cursor->shape && cursor->uses == 1; ++count) {
        const Operation& user = region.at(cursor->users.front());
        if (!std::holds_alternative<Pointwise>(index.at(user.id)->operation)
            || cursor->shape != user.shape
            || std::ranges::find(unary, lowercase(user.name)) == std::end(unary))
            break;
        result.push_back(user.name);
        cursor = &user;
    }
    return result;
}

Dimension
product(std::span<const Dimension> dimensions) {
    Dimension size = 1;
    for (const Dimension value : dimensions) {
        if (value < 0)
            throw std::invalid_argument("Negative schedule extent");
        if (value && size > std::numeric_limits<Dimension>::max() / value)
            throw std::overflow_error("Schedule extent product exceeds 64-bit range");
        size *= value;
    }
    return size;
}

std::optional<Dense>
direct_convolution(const Convolution& c) {
    const auto uniform = [](const Shape& dims, Dimension value) {
        return !dims.empty()
               && std::ranges::all_of(dims, [value](Dimension d) { return d == value; });
    };
    if (!c.batch
        || !c.height
        || !c.width
        || !c.inputs
        || !c.outputs
        || c.kh != 1
        || c.kw != 1
        || c.groups != 1
        || c.depthwise != false
        || c.transposed != false
        || !uniform(c.stride, 1)
        || !uniform(c.padding, 0))
        return {};
    return Dense{1, product(std::array{*c.batch, *c.height, *c.width}), *c.outputs, *c.inputs};
}

template <class Job, class Key>
bool
assign(
    std::vector<Job>& jobs,
    std::map<Key, std::size_t>& lookup,
    const Key& key,
    Id id,
    std::size_t cap,
    Job job
) {
    const auto found = lookup.find(key);
    if (found != lookup.end()) {
        jobs[found->second].instances.push_back(id);
        return true;
    }
    if (jobs.size() >= cap)
        return false;
    lookup.emplace(key, jobs.size());
    job.instances.push_back(id);
    jobs.push_back(std::move(job));
    return true;
}

using AttentionIndex = std::map<std::pair<Attention, bool>, std::size_t>;
using RowIndex = std::map<std::tuple<std::string, Dimension, Dimension>, std::size_t>;

void
attention(Batch& batch, AttentionIndex& index, std::size_t cap, Id id, const AttentionFacts& a) {
    const auto skip = [&](std::string reason) {
        batch.exclusions.push_back({id, std::move(reason)});
    };
    if (a.masked != false)
        return skip(
            a.masked == true ? "custom_attn_mask_not_modeled_in_standard_flash_solver"
                             : "unknown_or_invalid_attn_mask_metadata"
        );
    if (!a.dropout_declared)
        return skip("unknown_sdpa_dropout_metadata");
    if (a.dropout != 0.)
        return skip("sdpa_dropout_nonzero_or_invalid");
    const auto& [b, hq, hkv, nq, nkv, dq, dv] = a.dimensions;
    if (b <= 0 || hq <= 0 || nq <= 0 || nkv <= 0 || dq <= 0)
        return skip("incomplete_sdpa_shape_metadata");
    if (hkv <= 0 || dv <= 0 || !a.causal)
        return skip("incomplete_sdpa_kv_or_causal_metadata");
    if (hq % hkv != 0)
        return skip(
            "indivisible_gqa_heads(hq=" + std::to_string(hq) + ",hkv=" + std::to_string(hkv) + ")"
        );
    if (!assign(
            batch.attention,
            index,
            std::pair{a.dimensions, *a.causal},
            id,
            cap,
            AttentionJob{a.dimensions, *a.causal, {}}
        ))
        skip("exceeded_unique_attention_cap");
}

std::string_view
reduction_kind(const std::string& operation) {
    const std::string name = lowercase(operation);
    if (name == "rms_norm")
        return "rmsnorm";
    if (name == "native_layer_norm" || name == "layer_norm")
        return "layernorm";
    if (name == "_softmax" || name == "softmax")
        return "softmax";
    return {};
}

void
reduction(
    Batch& batch,
    RowIndex& index,
    std::size_t cap,
    const Operation& op,
    const ReductionFacts& r
) {
    const auto skip = [&](std::string reason) {
        batch.exclusions.push_back({op.id, std::move(reason)});
    };
    const std::string kind{reduction_kind(op.name)};
    if (kind.empty())
        return;
    if (kind == "softmax" && !r.last_axis)
        return skip("non_last_dim_or_unknown_softmax_axis");
    const std::span<const Dimension> dims =
        op.shape && !op.shape->empty() ? *op.shape : r.input_shape;
    if (dims.empty())
        return skip("missing_tensor_shape");
    if (std::ranges::any_of(dims, [](Dimension d) { return d <= 0; }))
        return skip("non_positive_tensor_dim");
    std::size_t width_rank = 1;
    if (kind != "softmax") {
        width_rank = r.normalized.size();
        if (!width_rank || width_rank > dims.size())
            return skip("missing_normalized_shape_metadata");
        if (!std::ranges::equal(dims.last(width_rank), r.normalized))
            return skip("normalized_shape_mismatch");
    }
    const Dimension rows = product(dims.first(dims.size() - width_rank));
    const Dimension width = product(dims.last(width_rank));
    if (!assign(
            batch.reductions,
            index,
            std::tuple{kind, rows, width},
            op.id,
            cap,
            ReductionJob{kind, rows, width, {}}
        ))
        skip("exceeded_unique_reduction_cap");
}
} // namespace

bool
starts_schedule(std::string_view kind, const std::string& name) {
    return kind == "gemm" || kind == "conv" || kind == "sdpa" || !reduction_kind(name).empty();
}

void
WorkLedger::record(Id id, std::optional<double> flops, std::optional<double> traffic) {
    all.push_back(id);
    if (!flops
        || !traffic
        || !std::isfinite(*flops)
        || !std::isfinite(*traffic)
        || *flops < 0.
        || *traffic < 0.)
        invalid.push_back(id);
    else if (*flops > 0. || *traffic > 0.)
        required.push_back(id);
}

Batch
prepare(const semantics::Region& region, std::span<const OperationFacts> facts, Limits limits) {
    Batch batch;
    Index index;
    index.reserve(facts.size());

    struct Candidate {
        Id id;
        Dense dims;
        double work;
    };

    std::vector<Candidate> dense;
    AttentionIndex attn;
    RowIndex rows;
    if (facts.size() != region.operations().size())
        throw std::invalid_argument("Expected schedule facts for every operation");
    for (const OperationFacts& fact : facts) {
        const Operation& op = region.at(fact.id);
        if (!index.emplace(op.id, &fact).second)
            throw std::invalid_argument("Duplicate operation in schedule facts");
        std::optional<Dense> shape;
        if (const auto* gemm = std::get_if<Dense>(&fact.operation))
            shape = *gemm;
        else if (const auto* conv = std::get_if<Convolution>(&fact.operation)) {
            shape = direct_convolution(*conv);
            if (!shape)
                batch.skipped_convolutions.push_back(op.id);
        } else if (const auto* a = std::get_if<AttentionFacts>(&fact.operation)) {
            attention(batch, attn, limits.attention, op.id, *a);
        }
        if (!std::holds_alternative<AttentionFacts>(fact.operation)) {
            reduction(batch, rows, limits.reduction, op, fact.reduction);
        }
        if (shape) {
            const bool valid = fact.work && std::isfinite(*fact.work) && *fact.work >= 0.;
            if (!valid)
                ++batch.invalid;
            dense.push_back({op.id, *shape, valid ? *fact.work : 0.});
        }
    }

    batch.eligible = dense.size();
    std::stable_sort(dense.begin(), dense.end(), [](const Candidate& a, const Candidate& b) {
        return a.work > b.work;
    });
    const double scale = dense.empty() || dense.front().work == 0. ? 1. : dense.front().work;
    double correction = 0.;
    std::map<std::pair<Dense, std::vector<std::string>>, std::size_t> cache;
    for (const Candidate& candidate : dense) {
        // Normalize before summing: a trace can exceed the double range even
        // though every contribution and the resulting percentage are finite.
        const double weight = candidate.work / scale;
        const double next = batch.scaled_total + weight;
        correction += (batch.scaled_total - next) + weight;
        batch.scaled_total = next;
        const auto key =
            std::pair{candidate.dims, epilogue(region, *index.at(candidate.id), index)};
        if (assign(
                batch.gemms,
                cache,
                key,
                candidate.id,
                limits.gemm,
                GemmJob{candidate.dims, key.second, {}}
            ))
            batch.assignments.push_back({candidate.id, cache.at(key), weight});
    }
    batch.scaled_total += correction;
    return batch;
}

Coverage
Batch::coverage(const std::vector<bool>& feasible) const {
    if (feasible.size() != gemms.size())
        throw std::invalid_argument("Expected one feasibility result per GEMM signature");
    Coverage result{};
    result.eligible = eligible;
    result.invalid = invalid;
    std::set<Dense> attempted, solved;
    for (std::size_t i = 0; i < gemms.size(); ++i) {
        attempted.insert(gemms[i].dimensions);
        if (feasible[i]) {
            solved.insert(gemms[i].dimensions);
            ++result.feasible_jobs;
        }
    }
    result.attempted_shapes = attempted.size();
    result.feasible_shapes = solved.size();
    double work = 0.;
    for (const Assignment& item : assignments) {
        if (feasible.at(item.job)) {
            ++result.feasible_instances;
            work += item.scaled_work;
        }
    }
    if (!invalid)
        result.work_percent =
            scaled_total > 0. ? work / scaled_total * 100. : (eligible ? 0. : 100.);
    return result;
}
} // namespace proofline::kernels::signatures
