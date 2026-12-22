#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace proofline::kernels {
using StageSize = std::uint64_t;
enum class StageFamily { Gemm, Convolution, Attention, Reduction, Other };

struct StageTiles {
    StageSize gemm_small_rows, gemm_large_rows, gemm_columns, attention_rows, reduction_elements,
        convolution_elements, elementwise_elements, unknown_dense_elements, unknown_other_elements;
};

struct StageGrid {
    StageFamily family;
    std::optional<StageSize> rows, columns, batch;
    std::optional<StageSize> elements, query_length, query_count, reduction_blocks;
};

// Missing shape facts defer the CTA estimate to the exact traffic model.
// A known zero-size shape is distinct from an absent shape.
[[nodiscard]] std::optional<StageSize> known_blocks(const StageGrid&, const StageTiles&);

enum class WeightOrigin { None, Explicit, Embedding, Projection, DenseResidual, AffineNorm };

template <class Q>
struct StageStorage {
    std::optional<StageSize> elements;
    Q output_bytes;
    std::optional<Q> saved_bytes;
    WeightOrigin origin;
    // Explicit load bytes, or the number of affine normalization elements.
    Q amount;
    StageSize inner, columns, batch;
    bool bias;
};

template <class Q>
struct StageWork {
    StageGrid grid;
    StageStorage<Q> storage;
    Q flops, traffic, tiled_traffic;
};

template <class Q>
struct StageMachine {
    StageTiles tiles;
    Q processors, activation_bytes, weight_bytes, flops_per_second, bytes_per_second;
};

template <class Q>
struct StageDemand {
    Q blocks, compute_us, tiled_us, memory_us, active_us, tail_us;
    Q output_bytes, consumer_read_bytes, store_us, load_us, read_us;
};

// The host may instantiate this arithmetic with arbitrary-precision rationals.
// Every dimension and wave ceiling stays in that arithmetic until rendering.
template <class Q, class Arithmetic>
class StageLedger {
    StageMachine<Q> machine_;
    Arithmetic math_;
    Q zero_, one_, two_, us_per_byte_, us_per_flop_;

public:
    StageLedger(const StageMachine<Q>& machine, Arithmetic math)
        : machine_(machine),
          math_(math),
          zero_(math.number(0)),
          one_(math.number(1)),
          two_(math.number(2)),
          us_per_byte_(math.number(1000000) / machine.bytes_per_second),
          us_per_flop_(math.number(1000000) / machine.flops_per_second) {}

    [[nodiscard]] Q
    blocks(const StageGrid& grid, const Q& work, const Q& bytes, const Q& tiled) const {
        const StageTiles& t = machine_.tiles;
        if (const auto known = known_blocks(grid, t))
            return math_.number(*known);
        const Q& demand = std::max(bytes, tiled);
        if (demand <= zero_ && work <= zero_)
            return zero_;
        const Q width = std::max(machine_.activation_bytes, one_ / two_);
        const bool dense =
            grid.family == StageFamily::Gemm || grid.family == StageFamily::Convolution;
        const Q tile = math_.number(dense ? t.unknown_dense_elements : t.unknown_other_elements);
        return std::max(one_, math_.ceil((demand / width) / tile));
    }

    [[nodiscard]] std::pair<Q, Q>
    transfers(const StageStorage<Q>& s, const Q& bytes) const {
        Q output = s.elements ? math_.number(*s.elements) * s.output_bytes
                              : (s.saved_bytes && *s.saved_bytes > zero_ ? *s.saved_bytes
                                                                         : bytes / math_.number(4));
        output = std::min(bytes, output);
        Q weights = zero_;
        switch (s.origin) {
        case WeightOrigin::None:
            break;
        case WeightOrigin::Explicit:
            weights = s.amount;
            break;
        case WeightOrigin::Embedding:
            weights = std::min(bytes - output, output);
            break;
        case WeightOrigin::Projection:
            weights = math_.number(s.batch)
                      * math_.number(s.inner)
                      * math_.number(s.columns)
                      * machine_.weight_bytes;
            break;
        case WeightOrigin::DenseResidual:
            weights = std::max(zero_, bytes - two_ * output);
            break;
        case WeightOrigin::AffineNorm:
            weights = (s.bias ? two_ : one_) * s.amount * machine_.activation_bytes;
            break;
        }
        weights = std::min(bytes, weights);
        const Q total = output + weights;
        if (total > bytes && bytes > zero_) {
            output = (output * bytes) / total;
            weights = (weights * bytes) / total;
        }
        return {output, weights};
    }

    [[nodiscard]] StageDemand<Q>
    price(const StageWork<Q>& s) const {
        const Q ctas = blocks(s.grid, s.flops, s.traffic, s.tiled_traffic);
        const Q compute = s.flops * us_per_flop_;
        const Q tiled = s.tiled_traffic * us_per_byte_;
        const Q memory = std::max(s.traffic, s.tiled_traffic) * us_per_byte_;
        const Q active = std::max(compute, memory);
        const Q& sms = machine_.processors;
        Q tail = zero_;
        if (ctas > zero_) {
            const Q waves = math_.ceil(ctas / sms);
            tail =
                active * (ctas >= sms ? (waves * sms - ctas) / ctas : (sms - ctas) / (two_ * sms));
        }
        const auto [output, weights] = transfers(s.storage, s.traffic);
        const Q read = std::max(zero_, s.traffic - weights - output);
        return {
            ctas,
            compute,
            tiled,
            memory,
            active,
            tail,
            output,
            read,
            output * us_per_byte_,
            weights * us_per_byte_,
            read * us_per_byte_
        };
    }
};

[[nodiscard]] std::vector<StageDemand<double>>
prepare_stages(const StageMachine<double>& machine, std::span<const StageWork<double>> stages);
} // namespace proofline::kernels
