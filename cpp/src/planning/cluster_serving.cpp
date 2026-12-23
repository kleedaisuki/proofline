#include <algorithm>
#include <cmath>
#include <limits>
#include <proofline/decimal.hpp>
#include <proofline/planning/cluster_serving.hpp>
#include <stdexcept>
#include <utility>

namespace proofline::planning {
serving::DepthProfile
serving::depth_profile(std::span<const fleet::Depth> distribution, Count batch, double compaction) {
    const fleet::BatchMoments m = fleet::moments(distribution, batch);
    const double continuous = m.mean * (1 + compaction);
    const double waste = std::max(0.0, (1.0 - m.mean / std::max(m.expected_max, 1e-9)) * 100.0);
    return {batch, m, waste, continuous, m.expected_max / std::max(continuous, 1e-9)};
}

namespace {
using namespace serving;
using decimal::round_scaled;

Traffic
traffic(const Demand& d) {
    if (d.histogram.empty()) {
        if (!(d.prompt >= 1 && d.generation >= 1))
            throw std::invalid_argument("serving: expected positive prompt and generation lengths");
        const double variance = std::log(1.0 + d.prompt_cv * d.prompt_cv);
        const auto quantile = [&](double p) {
            if (d.prompt_cv <= 1e-6)
                return d.prompt;
            const double mu = std::log(d.prompt) - 0.5 * variance;
            return std::max(1.0, std::exp(mu + std::sqrt(variance) * fleet::normal_quantile(p)));
        };
        return {
            {d.prompt, quantile(.5), quantile(.95), quantile(.99)},
            d.generation,
            d.prompt_cv,
            d.generation_cv
        };
    }
    double weight = 0, prompt = 0, generation = 0, pv = 0, gv = 0;
    for (const Bucket& b : d.histogram) {
        if (!(b.weight > 0 && b.prompt >= 1 && b.generation >= 1))
            throw std::invalid_argument("serving: invalid request mix bucket");
        weight += b.weight;
    }
    std::vector<std::pair<double, double>> support;
    for (const Bucket& b : d.histogram) {
        const double probability = b.weight / weight;
        prompt += b.prompt * probability;
        generation += b.generation * probability;
        support.emplace_back(b.prompt, probability);
    }
    for (const Bucket& b : d.histogram) {
        const double probability = b.weight / weight;
        pv += probability * ((b.prompt - prompt) * (b.prompt - prompt));
        gv += probability * ((b.generation - generation) * (b.generation - generation));
    }
    std::sort(support.begin(), support.end());
    const auto quantile = [&](double p) {
        double cumulative = 0;
        for (const auto& [length, mass] : support) {
            cumulative += mass;
            if (cumulative >= p)
                return length;
        }
        return support.back().first;
    };
    return {
        {prompt, quantile(.5), quantile(.95), quantile(.99)},
        generation,
        std::sqrt(pv) / std::max(prompt, 1.0),
        std::sqrt(gv) / std::max(generation, 1.0)
    };
}

struct Residency {
    const Request& r;
    double usable, kv;

    Count
    batch_limit(Count tp, Count ep) const {
        const Count ranks = std::max(tp, ep);
        const double weights = r.backbone_bytes / tp + r.expert_bytes / ranks;
        const double remaining = std::max(0.0, usable - weights) * ranks;
        if (remaining < kv)
            return 0;
        const double divisor = std::max(kv, 1.0);
        // Match floor division of real byte counts including values next to an
        // exact multiple (the rounded quotient alone can overstate capacity).
        const double whole = (remaining - std::fmod(remaining, divisor)) / divisor;
        if (!std::isfinite(whole))
            throw std::invalid_argument("serving: non-finite batch capacity");
        if (whole >= static_cast<double>(std::numeric_limits<Count>::max()))
            return std::numeric_limits<Count>::max();
        return std::max<Count>(1, static_cast<Count>(std::round(whole)));
    }

    Count
    minimum_group() const {
        Count group = 1;
        while (group < r.world_size
               && r.backbone_bytes + r.expert_bytes + kv * group > usable * group) {
            if (group > std::numeric_limits<Count>::max() / 2)
                return r.world_size;
            group *= 2;
        }
        return group;
    }
};

struct Pools {
    Pool prefill, decode;
    bool moe;
};

Pools
pools(const Request& r, const Residency& residency) {
    const Policy& p = r.policy;
    const Count ranks = r.world_size;
    const Count minimum = residency.minimum_group();
    const bool moe = r.model.experts > 0 && r.model.top_k > 0;
    const auto divides = [&](Count n) {
        return moe && std::fmod(r.model.experts, static_cast<double>(n)) == 0.0;
    };
    const Count pt = r.prefill_tp.value_or(std::min({minimum, r.fabric.scale_up_size, ranks}));
    const Count dt = r.decode_tp.value_or(std::min({minimum, r.fabric.ranks_per_node, ranks}));
    const Count pe =
        r.prefill_ep == 1 && pt >= p.auto_prefill_ep && divides(pt) ? pt : r.prefill_ep;
    Count de = r.decode_ep.value_or(1);
    if (moe && !r.decode_ep) {
        const Count available = ranks >= p.split_pool_minimum ? ranks / 2 : ranks;
        const Count target =
            std::max(minimum, std::min(available, std::max(r.fabric.scale_up_size, p.min_wide_ep)));
        for (Count choice : p.ep)
            if (choice > de
                && choice >= dt
                && choice <= target
                && choice <= ranks
                && divides(choice))
                de = choice;
    }
    const auto fit = [&](Count tp, Count ep) {
        const Count size = std::max(tp, ep);
        if (size <= ranks)
            return Pool{tp, ep, size};
        ep = std::min(ep, ranks);
        return Pool{std::min(tp, ranks), divides(ep) ? ep : 1, ranks};
    };
    return {fit(pt, pe), fit(dt, de), moe};
}

struct Prefix {
    double hit, imbalance;
};

struct Choice {
    Count batch;
    fleet::Decode decode;
    double qps;
};

struct Scenario {
    const Request& r;
    const Policy& p;
    const Demand& demand;
    const Traffic& mix;
    const Residency& memory;
    Pools layout;
    fleet::Service service;
    double mean_depth;

    Prefix
    prefix(Count replicas) const {
        if (replicas <= 1 || r.prefix_hit <= 0)
            return {r.prefix_hit, 1};
        if (r.router == Router::round_robin)
            return {r.prefix_hit / std::pow(static_cast<double>(replicas), p.round_robin_decay), 1};
        const double levels = std::log2(static_cast<double>(replicas));
        return {
            r.prefix_hit * std::max(p.prefix_floor, 1.0 - p.prefix_decay * levels),
            1.0 + std::min(p.imbalance_max, p.imbalance_growth * levels)
        };
    }

    // Batch endpoints and all configured anchors participate even on sparse grids.
    std::vector<Choice>
    choices(Count tp, Count ep, Count limit, bool split) const {
        const double growth = split ? p.decode_growth : p.colocated_growth;
        const std::vector<Count>& anchors = split ? p.decode_batches : p.colocated_batches;
        std::vector<Count> grid{limit};
        for (Count anchor : anchors)
            if (anchor > 0 && anchor <= limit)
                grid.push_back(anchor);
        for (Count b = 1; b < limit;) {
            grid.push_back(b);
            const double next = round_scaled(b * growth, 1);
            if (next >= static_cast<double>(limit))
                break;
            b = std::max(b + 1, static_cast<Count>(next));
        }
        std::sort(grid.begin(), grid.end());
        grid.erase(std::unique(grid.begin(), grid.end()), grid.end());
        std::vector<double> depths(grid.size(), mean_depth);
        if (!demand.depth.empty()) {
            for (std::size_t i = 0; i < grid.size(); ++i) {
                const DepthProfile m = depth_profile(demand.depth, grid[i], p.compaction_overhead);
                depths[i] =
                    round_scaled(demand.synchronous ? m.moments.expected_max : m.continuous, 1000);
            }
        }
        const std::vector<fleet::Decode> decoded = fleet::decode(service, tp, ep, grid, depths);
        std::vector<Choice> result;
        result.reserve(grid.size());
        for (std::size_t i = 0; i < grid.size(); ++i)
            result.push_back(
                {grid[i],
                 decoded[i],
                 (grid[i] * 1e3 / std::max(decoded[i].mean, 1e-6)) / std::max(mix.generation, 1.0)}
            );
        return result;
    }

    double
    target(double capacity) const {
        return demand.arrival_qps.value_or(capacity * p.target_utilization);
    }

    Throughput
    assess(
        Prefix h,
        double capacity,
        double rho,
        Latencies ttft,
        Latencies tpot,
        double wait
    ) const {
        const double arrival = target(capacity);
        const bool meets = rho < p.max_utilization
                           && ttft.p99 <= demand.ttft_slo_ms
                           && tpot.p99 <= demand.tpot_slo_ms;
        const double output = std::min(arrival, capacity) * mix.generation;
        const double cost =
            (r.world_size * r.hourly_usd_per_rank / 3600.0) * (1e6 / std::max(output, 1e-9));
        return {meets, h.hit, h.imbalance, capacity, arrival, rho, ttft, tpot, wait, output, cost};
    }

    // Ranking resolution is part of the serving policy's historical tie contract.
    static std::pair<bool, double>
    rank(const Throughput& q, double weight) {
        return {
            q.meets_slo,
            q.meets_slo
                ? round_scaled(q.output_tps, 10)
                : -round_scaled(q.ttft_ms.p99, 100) - round_scaled(q.tpot_ms.p99, 1000) * weight
        };
    }

    Colocated
    colocate() const {
        const Count tp =
            layout.moe ? layout.decode.tp : std::max(layout.prefill.tp, layout.decode.tp);
        const Count ep = layout.moe ? std::max(layout.prefill.ep, layout.decode.ep) : 1;
        const Count group = std::max(tp, ep);
        const Count lanes = group / tp;
        const Count replicas = r.world_size / group;
        const Count limit = memory.batch_limit(tp, ep);
        Colocated best{group, replicas, limit ? Limit::none : Limit::memory};
        if (!limit)
            return best;
        const Prefix h = prefix(replicas * lanes);
        const fleet::Prefill pre = fleet::prefill(service, tp, ep, mix.prompts, h.hit, mean_depth);
        const double generation = std::max(mix.generation, 1.0);
        const double blocking = r.chunked ? pre.mean / generation : pre.mean * p.hol_mean;
        const double p95 = r.chunked ? blocking * p.chunked_p95 : pre.p95 * p.hol_p95;
        const double p99 = r.chunked ? pre.p99 / generation * p.chunked_p99 : pre.p99 * p.hol_p99;
        const double pre_qps = lanes * (1e3 / std::max(pre.mean, 1e-6));
        for (const Choice& c : choices(tp, ep, limit, false)) {
            const Latencies tpot{c.decode.mean + blocking, c.decode.p95 + p95, c.decode.p99 + p99};
            const double dec_qps = (c.batch * 1e3 / std::max(tpot.p50, 1e-6)) / generation;
            const double replica =
                1.0 / (1.0 / std::max(pre_qps, 1e-9) + 1.0 / std::max(dec_qps, 1e-9));
            const double capacity = replica * replicas / h.imbalance;
            const double rho = target(capacity) / std::max(capacity, 1e-9);
            const fleet::Wait w = fleet::wait(
                1e3 / std::max(replica / lanes, 1e-6),
                std::max(mix.prompt_cv, mix.generation_cv),
                demand.arrival_cv,
                replicas * lanes,
                rho
            );
            const Throughput score = assess(
                h,
                capacity,
                rho,
                {pre.p50 + w.p50, pre.p95 + w.p95, pre.p99 + w.p99},
                tpot,
                w.p99
            );
            if (!best.batch
                || rank(score, p.overload_weight) > rank(best.throughput, p.overload_weight))
                best = {group, replicas, Limit::none, c.batch, score, p99};
        }
        return best;
    }

    Transfer
    handoff(Count pre, Count dec, double hit) const {
        const double bytes = mix.prompts.mean * r.kv_per_token * (1.0 - p.kv_reuse * hit);
        TransferPath path = r.transfer;
        if (path == TransferPath::automatic)
            path = r.world_size <= r.fabric.scale_up_size ? TransferPath::scale_up
                   : r.world_size <= r.fabric.leaf_size   ? TransferPath::leaf
                                                          : TransferPath::spine;
        const fleet::Link link = path == TransferPath::scale_up ? r.fabric.scale_up
                                 : path == TransferPath::leaf
                                     ? r.fabric.effective_leaf(p.kv_leaf_load)
                                     : r.fabric.effective_spine(p.kv_spine_load);
        const Count links = std::min(layout.prefill.size, layout.decode.size);
        const double raw = link.latency / 1e3 + bytes / (links * link.bandwidth * 1e9) * 1e3;
        const double capacity = std::min(pre, dec) * link.bandwidth;
        // Transfer contract uses milliseconds at microsecond resolution, QPS to hundredths.
        return {
            path,
            bytes,
            raw,
            round_scaled(raw * (r.layerwise ? p.layerwise_exposure : 1.0), 1000),
            capacity,
            round_scaled(capacity * 1e9 / std::max(bytes, 1.0), 100),
            0.0,
            false
        };
    }

    Disaggregated
    split(Count np, Count nd, const Choice& choice) const {
        const Pool& a = layout.prefill;
        const Pool& b = layout.decode;
        const Count lanes = np * (a.size / a.tp);
        const Prefix h = prefix(lanes);
        const fleet::Prefill pre =
            fleet::prefill(service, a.tp, a.ep, mix.prompts, h.hit, mean_depth);
        Transfer kv = handoff(np * a.size, nd * b.size, h.hit);
        const double prefill_qps = (lanes * 1e3 / std::max(pre.mean, 1e-6)) / h.imbalance;
        const double decode_qps = nd * choice.qps;
        const double capacity = std::min({prefill_qps, decode_qps, kv.capacity_qps});
        const double arrival = target(capacity);
        const double rho_pre = arrival / std::max(prefill_qps, 1e-9);
        const double rho_dec = arrival / std::max(decode_qps, 1e-9);
        kv.utilization = arrival / std::max(kv.capacity_qps, 1e-9);
        kv.saturated = kv.utilization >= p.kv_saturation;
        const double rho = std::max({rho_pre, rho_dec, kv.utilization});
        const fleet::Wait w =
            fleet::wait(pre.mean, mix.prompt_cv, demand.arrival_cv, lanes, rho_pre);
        const double mult = 1.0 / (1.0 - std::min(p.kv_congestion_cap, kv.utilization));
        const Latencies ttft{
            pre.p50 + w.p50 + kv.exposed_ms * (1 + p.kv_median_delay * (mult - 1)),
            pre.p95 + w.p95 + kv.exposed_ms * (1 + p.kv_p95_delay * (mult - 1)),
            pre.p99 + w.p99 + kv.exposed_ms * mult
        };
        const fleet::Decode& t = choice.decode;
        const Throughput score = assess(h, capacity, rho, ttft, {t.mean, t.p95, t.p99}, w.p99);
        const Bottleneck bottleneck = capacity == prefill_qps  ? Bottleneck::prefill
                                      : capacity == decode_qps ? Bottleneck::decode
                                                               : Bottleneck::transfer;
        return {
            Limit::none,
            a,
            b,
            np,
            nd,
            r.world_size - np * a.size - nd * b.size,
            choice.batch,
            score,
            kv,
            prefill_qps,
            decode_qps,
            t.p99_multiplier,
            t.ep,
            bottleneck
        };
    }

    Disaggregated
    disaggregate() const {
        const Pool& a = layout.prefill;
        const Pool& b = layout.decode;
        if (r.world_size - a.size < b.size)
            return {Limit::ranks};
        const Count limit = memory.batch_limit(b.tp, b.ep);
        if (!limit || !memory.batch_limit(a.tp, a.ep))
            return {Limit::memory};

        const std::vector<Choice> batches = choices(b.tp, b.ep, limit, true);
        const auto score = [&](const Choice& c) {
            const bool meets = c.decode.p99 <= demand.tpot_slo_ms;
            return std::pair{meets, meets ? c.qps : -c.decode.p99};
        };
        const Choice& choice = *std::max_element(
            batches.begin(),
            batches.end(),
            [&](const Choice& x, const Choice& y) { return score(x) < score(y); }
        );
        const Count maximum = (r.world_size - a.size) / b.size;
        std::vector<Count> counts;
        if (maximum > p.split_limit) {
            counts.push_back(maximum);
            for (double fraction : p.split_fractions) {
                if (!(fraction > 0 && fraction <= 1))
                    throw std::invalid_argument("serving: split fractions must be in (0,1]");
                const double n = round_scaled(maximum * fraction, 1);
                counts.push_back(
                    n >= static_cast<double>(maximum) ? maximum
                                                      : std::max<Count>(1, static_cast<Count>(n))
                );
            }
        }
        for (Count n = 1; n <= std::min(maximum, p.split_limit); ++n)
            counts.push_back(n);
        // Match lexicographic (prefill replicas, decode replicas) tie breaking.
        const auto counts_key = [&](Count n) {
            return std::pair{(r.world_size - n * b.size) / a.size, n};
        };
        std::sort(counts.begin(), counts.end(), [&](Count x, Count y) {
            return counts_key(x) < counts_key(y);
        });
        counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
        Disaggregated best{Limit::none};
        for (Count n : counts) {
            const Disaggregated trial = split(counts_key(n).first, n, choice);
            if (!best.batch || rank(trial.throughput, 0) > rank(best.throughput, 0))
                best = trial;
        }
        return best;
    }
};
} // namespace

serving::Plan
plan_cluster_serving(const serving::Request& r) {
    const Policy& p = r.policy;
    const Demand& d = r.demand;
    if (r.world_size < 1
        || r.fabric.scale_up_size < 1
        || r.fabric.ranks_per_node < 1
        || r.prefill_ep < 1
        || r.prefill_tp.value_or(1) < 1
        || r.decode_tp.value_or(1) < 1
        || r.decode_ep.value_or(1) < 1)
        throw std::invalid_argument("serving: expected positive pool dimensions");
    if (!(p.decode_growth > 1
          && p.colocated_growth > 1
          && p.kv_congestion_cap >= 0
          && p.kv_congestion_cap < 1))
        throw std::invalid_argument("serving: invalid search growth or congestion cap");
    const Traffic mix = traffic(d);
    const Residency memory{
        r,
        r.device.vram_bytes * r.pool_fraction,
        (mix.prompts.mean + mix.generation) * r.kv_per_token
    };
    const fleet::Service service{
        r.model,
        r.device,
        r.fabric,
        r.backbone_bytes,
        r.expert_bytes,
        r.kv_per_token,
        mix.prompts.mean + 0.5 * mix.generation,
        r.skew,
        p.launches,
        p.congestion_load,
        {r.jitter, p.tail_probability, p.slowdown}
    };
    double mean = d.depth.empty() ? 1.0 : 0.0;
    for (const fleet::Depth& entry : d.depth)
        mean += entry.steps * entry.weight;
    const Scenario study{r, p, d, mix, memory, pools(r, memory), service, mean};
    Plan result{mix, memory.kv, std::nullopt, std::nullopt, Mode::colocated};
    if (r.mode != Mode::disaggregated)
        result.colocated = study.colocate();
    if (r.mode != Mode::colocated)
        result.disaggregated = study.disaggregate();
    if (!result.colocated)
        result.selected = Mode::disaggregated;
    else if (result.disaggregated && result.disaggregated->limit == Limit::none) {
        const Throughput& a = result.colocated->throughput;
        const Throughput& b = result.disaggregated->throughput;
        if (result.colocated->limit != Limit::none
            || (b.meets_slo && !a.meets_slo)
            || (b.meets_slo == a.meets_slo
                && round_scaled(b.output_tps, 10)
                       > round_scaled(a.output_tps, 10) * p.pd_threshold))
            result.selected = Mode::disaggregated;
    }
    if (!d.depth.empty()) {
        const auto attach = [&](auto& placement) {
            if (placement && placement->batch)
                placement->depth = depth_profile(d.depth, placement->batch, p.compaction_overhead);
        };
        attach(result.colocated);
        attach(result.disaggregated);
        // Keep the historical diagnostic batch when neither requested layout can fit.
        const Count selected = result.selected == Mode::colocated ? result.colocated->batch
                                                                  : result.disaggregated->batch;
        if (!selected)
            result.diagnostic_depth = depth_profile(d.depth, 32, p.compaction_overhead);
    }
    return result;
}
} // namespace proofline::planning
