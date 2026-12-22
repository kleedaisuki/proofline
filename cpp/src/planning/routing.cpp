#include "proofline/routing.hpp"
#include "proofline/inference_memory.hpp"
#include "proofline/roofline.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace proofline::routing {
namespace {
using Loads = std::vector<Count>;

Count
ceil_div(Count n, Count d) {
    return n / d + (n % d != 0);
}

void
require_rate(double value) {
    if (!(value > 0) || !std::isfinite(value))
        throw std::invalid_argument("throughput and bandwidth must be finite and positive");
}

// Alternate ranks before filling the next slot of each expert shard. The
// optimistic witness activates only ceil(K/ranks) slots in each nonempty rank.
Loads
spread(const Layer& layer, bool optimistic) {
    const Count total = layer.tokens * layer.top_k;
    const Count ranks = std::min(layer.experts, layer.ranks);
    const Count width = ceil_div(layer.experts, ranks);
    const Count slots = optimistic ? ceil_div(layer.top_k, ranks) : width;
    const Count full = layer.experts / width;
    const Count active = std::min(total, full * slots + std::min(slots, layer.experts % width));
    Loads loads(layer.experts);
    Count remaining = total;
    Count index = 0;
    for (Count slot = 0; slot < slots && index < active; ++slot) {
        for (Count i = slot; i < layer.experts && index < active; i += width) {
            loads[i] = std::min(layer.tokens, total / active + (index < total % active));
            remaining -= loads[i];
            ++index;
        }
    }
    // A partially populated final rank can force opening extra slots.
    for (Count& load : loads) {
        if (remaining == 0)
            break;
        const Count add = std::min(remaining, layer.tokens - load);
        load += add;
        remaining -= add;
    }
    return loads;
}

Loads
concentrate(const Layer& layer) {
    const Count total = layer.tokens * layer.top_k;
    const Count active = std::min(total, layer.experts);
    Count remaining = total - active;
    Loads loads(layer.experts);
    for (Count i = 0; i < active; ++i) {
        const Count add = std::min(remaining, layer.tokens - 1);
        loads[i] = 1 + add;
        remaining -= add;
    }
    return loads;
}

Loads
interpolate(const Layer& layer, const Loads& uniform, const Loads& concentrated, double skew) {
    if (skew <= 0.)
        return uniform;
    if (skew >= 1.)
        return concentrated;
    Loads loads(layer.experts);
    std::vector<double> fractions(layer.experts);
    std::vector<Count> order(layer.experts);
    std::iota(order.begin(), order.end(), Count{0});
    Count remaining = layer.tokens * layer.top_k;
    for (Count i = 0; i < layer.experts; ++i) {
        const double raw = (1. - skew) * uniform[i] + skew * concentrated[i];
        const Count amount =
            raw >= static_cast<double>(layer.tokens) ? layer.tokens : static_cast<Count>(raw);
        loads[i] = std::min(remaining, amount);
        remaining -= loads[i];
        fractions[i] = raw - loads[i];
    }
    // Stable ordering makes tied fractions deterministic. The second pass
    // absorbs multi-token roundoff beyond the exact integer range of doubles.
    std::stable_sort(order.begin(), order.end(), [&](Count a, Count b) {
        return fractions[a] > fractions[b];
    });
    for (const Count i : order) {
        if (remaining == 0)
            break;
        if (loads[i] < layer.tokens) {
            ++loads[i];
            --remaining;
        }
    }
    for (Count& load : loads) {
        if (!remaining)
            break;
        const Count add = std::min(remaining, layer.tokens - load);
        load += add;
        remaining -= add;
    }
    return loads;
}

Distribution
measure(const Layer& l, const Rates& rates, Loads loads) {
    Distribution result{std::move(loads)};
    const Count width = ceil_div(l.experts, l.ranks);
    const double n = static_cast<double>(l.tokens);
    const double gate_params = l.width * l.experts;
    const double gate_tensor = 2. * n * gate_params;
    const double gate_scalar = n * l.gate_flops * l.experts;
    const double expert_bytes = l.expert_params * rates.weight_bytes;
    const double shared_tokens = n * l.shared / l.ranks;
    const double shared_bytes = l.shared * expert_bytes / l.ranks;
    double padded_total = 0;
    for (Count begin = 0; begin < l.experts; begin += width) {
        Count active = 0;
        Count tokens = 0;
        double padded = 0;
        for (Count i = begin; i < std::min(begin + width, l.experts); ++i) {
            const Count load = result.loads[i];
            if (!load)
                continue;
            ++active;
            tokens += load;
            padded += static_cast<double>(ceil_div(load, l.tile)) * l.tile;
            result.max_load = std::max(result.max_load, load);
            if (!result.min_active_load || load < result.min_active_load)
                result.min_active_load = load;
        }
        result.max_rank_load = std::max(result.max_rank_load, tokens);
        result.active += active;
        padded_total += padded;
        const double tensor =
            gate_tensor / l.ranks + (padded + shared_tokens) * (2. * l.expert_params);
        const double scalar = gate_scalar / l.ranks + (tokens + shared_tokens) * l.activation_flops;
        const double weights =
            active * expert_bytes + shared_bytes + gate_params * rates.weight_bytes / l.ranks;
        const double activations = (n + 2. * tokens) * l.width * rates.activation_bytes;
        const double steps = (active || l.shared) ? 2. : 1.;
        const auto bound = roofline::evaluate(
            tensor,
            weights + activations,
            steps,
            rates.tensor_flops,
            rates.bandwidth,
            rates.step_seconds
        );
        result.seconds = std::max({result.seconds, bound.seconds, scalar / rates.scalar_flops});
    }
    const double routed = n * l.top_k;
    const double work_per_token = 2. * l.expert_params + l.activation_flops;
    result.work = gate_tensor + gate_scalar + (routed + n * l.shared) * work_per_token;
    result.padded_work = gate_tensor + gate_scalar + (padded_total + n * l.shared) * work_per_token;
    result.weight_bytes = (static_cast<double>(result.active) + l.shared) * expert_bytes
                          + gate_params * rates.weight_bytes;
    result.total_bytes = result.weight_bytes + (n + 2. * routed) * l.width * rates.activation_bytes;
    return result;
}

double
active_fraction(Count k, Count experts, Count tokens) {
    if (experts == 0 || k == 0)
        return 1.;
    const double p = static_cast<double>(k) / experts;
    return inference::fraction_read(p, static_cast<double>(tokens));
}

void
validate(const Layer& layer, const Rates& rates) {
    require_rate(rates.tensor_flops);
    require_rate(rates.scalar_flops);
    require_rate(rates.bandwidth);
    if (!layer.tokens || !layer.top_k || layer.top_k > layer.experts || !layer.ranks || !layer.tile)
        throw std::invalid_argument("expected nonempty routing layer with K <= expert count");
    if (layer.tokens > std::numeric_limits<Count>::max() / layer.top_k)
        throw std::overflow_error("routing assignment count exceeds uint64");
}
} // namespace

Distribution
evaluate_loads(const Layer& layer, const Rates& rates, Loads loads) {
    validate(layer, rates);
    if (loads.size() != layer.experts)
        throw std::invalid_argument("loads must contain one token count per routed expert");
    Count remaining = layer.tokens * layer.top_k;
    for (const Count load : loads) {
        if (load > layer.tokens)
            throw std::invalid_argument("loads cannot assign a token twice to the same expert");
        if (load > remaining)
            throw std::invalid_argument("sum(loads) exceeds top_k * n_tokens");
        remaining -= load;
    }
    if (remaining)
        throw std::invalid_argument("sum(loads) is less than top_k * n_tokens");
    return measure(layer, rates, std::move(loads));
}

Envelope
evaluate(const Layer& layer, const Rates& rates, double skew) {
    validate(layer, rates);
    if (!std::isfinite(skew))
        throw std::invalid_argument("skew must be finite");
    Loads collapsed(layer.experts);
    std::fill_n(collapsed.begin(), layer.top_k, layer.tokens);
    Loads uniform = spread(layer, false);
    Loads concentrated = concentrate(layer);
    Loads interpolated = interpolate(layer, uniform, concentrated, skew);
    return {
        measure(layer, rates, std::move(collapsed)),
        measure(layer, rates, std::move(uniform)),
        measure(layer, rates, std::move(concentrated)),
        measure(layer, rates, std::move(interpolated)),
        measure(layer, rates, spread(layer, true)).seconds,
        layer.experts * active_fraction(layer.top_k, layer.experts, layer.tokens),
    };
}

Placement
place(const Footprint& model, const Cache& cache, const Tiers& tiers) {
    if (!cache.compression_stride || !model.verify_tokens || model.top_k > model.experts)
        throw std::invalid_argument("invalid verification count, KV stride or expert count");
    if (cache.prompt > std::numeric_limits<Count>::max() - cache.generated)
        throw std::overflow_error("context length exceeds uint64");
    require_rate(tiers.device_bandwidth);
    const double host_bw = tiers.unified ? tiers.device_bandwidth : tiers.host_bandwidth;
    const double link_bw = tiers.unified ? tiers.device_bandwidth : tiers.link_bandwidth;
    require_rate(host_bw);
    require_rate(link_bw);
    const inference::Positions positions{
        static_cast<double>(cache.global_layers),
        static_cast<double>(cache.sliding_layers),
        cache.window,
        cache.budget,
        cache.compression_stride
    };
    const auto cache_bytes = [&](double length) {
        return positions.weighted(length) * cache.bytes_per_position;
    };
    const Count mid = cache.prompt + cache.generated / 2;
    const double pinned = model.backbone
                          + cache_bytes(static_cast<double>(cache.prompt + cache.generated))
                          + model.state
                          + model.speculative;
    const double capacity = std::max(0., tiers.device_bytes - pinned);
    const double resident = model.expert_pool > 0 ? std::min(1., capacity / model.expert_pool) : 1.;
    const Count layers =
        resident == 1. ? model.layers : static_cast<Count>(resident * model.layers);
    const double spill = model.expert_pool * (1. - resident);
    const double host_bytes = spill + model.host_table;
    const bool fits = tiers.unified
                          ? pinned + model.expert_pool + model.host_table <= tiers.device_bytes
                          : pinned <= tiers.device_bytes && host_bytes <= tiers.host_bytes;
    const double fraction = active_fraction(model.top_k, model.experts, model.verify_tokens);
    const double read = cache_bytes(positions.reads(mid)) + 2. * model.state;
    const double gpu_time =
        (model.backbone + read + model.expert_pool * resident * fraction) / tiers.device_bandwidth;
    const double exchange = tiers.unified
                                ? 0.
                                : (model.layers - layers) * model.link_bytes_per_layer
                                      + (model.host_table > 0 ? model.link_table_bytes : 0.);
    return {
        fraction,
        pinned,
        resident,
        layers,
        host_bytes,
        fits,
        gpu_time + spill * fraction / host_bw + exchange / link_bw,
        gpu_time + spill * fraction / link_bw,
        gpu_time + spill / link_bw
    };
}
} // namespace proofline::routing
