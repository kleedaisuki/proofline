#include <proofline/decimal.hpp>
#include <proofline/transformation/gguf_advice.hpp>
#include <proofline/transformation/waterfall.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace proofline::transformation::gguf {
namespace {
using decimal::round_scaled;

Count
columns(Count batch, Count tokens) {
    if (tokens >= std::numeric_limits<Count>::max() / batch)
        throw std::overflow_error("GGUF verification batch exceeds native range");
    return batch * (tokens + 1);
}

// Keep only present layers and preserve the GGML sibling order in blocker
// samples even when the file interleaves weights from many different layers.
constexpr std::array<std::string_view, 7> siblings{
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_qkv.weight",
    "attn_gate.weight",
    "ssm_alpha.weight",
    "ssm_beta.weight"
};

struct Layer {
    std::array<const Tensor*, siblings.size()> inputs{};
    const Tensor* gate{};
    const Tensor* up{};
};

double
packing(const Study& s, std::span<const Tensor> tensors, double dispatch_us, Advice& out) {
    const Policy& p = s.policy;
    const Count sms = std::max<Count>(1, s.target.sms);
    double nonlinear = 0, idle_us = 0, intermediate = 0;
    std::map<Count, Layer> layers;
    for (const Tensor& tensor : tensors) {
        const std::string_view name = tensor.name;
        if (name == "token_embd.weight" || name.find(".nextn.") != std::string_view::npos)
            continue;
        if (tensor.nonlinear)
            nonlinear += tensor.payload_bytes;
        if (!name.starts_with("blk."))
            continue;
        Count index{};
        const auto [end, error] =
            std::from_chars(name.data() + 4, name.data() + name.size(), index);
        if (error != std::errc{}
            || end == name.data() + name.size()
            || *end != '.'
            || index >= s.weights.layers)
            continue;
        if (tensor.rank == 2) {
            const Count blocks =
                tensor.rows / p.rows_per_block + (tensor.rows % p.rows_per_block != 0);
            if (blocks < sms / 2) {
                ++out.skinny;
                const double idle = 1.0 - static_cast<double>(blocks) / sms;
                idle_us += dispatch_us * (p.idle_tax + idle);
            }
        }
        const std::string_view key = name.substr(end - name.data() + 1);
        if (key == "ffn_gate.weight")
            layers[index].gate = &tensor;
        else if (key == "ffn_up.weight")
            layers[index].up = &tensor;
        else {
            const auto match = std::ranges::find(siblings, key);
            if (match != siblings.end())
                layers[index].inputs[match - siblings.begin()] = &tensor;
        }
    }
    out.nonlinear_share = nonlinear / std::max(1., std::trunc(s.weights.active_bytes));
    for (const auto& [index, layer] : layers) {
        std::array<Count, siblings.size()> formats{};
        auto last = formats.begin();
        for (const Tensor* tensor : layer.inputs) {
            if (!tensor)
                continue;
            if (std::find(formats.begin(), last, tensor->type) == last)
                *last++ = tensor->type;
            else
                ++out.siblings;
        }
        if (last - formats.begin() > 1 && out.blockers.size() < 4) {
            Blocker sample{index, {}};
            for (std::size_t i = 0; i < siblings.size(); ++i)
                if (layer.inputs[i])
                    sample.formats.emplace_back(siblings[i], layer.inputs[i]->type);
            out.blockers.push_back(std::move(sample));
        }
        if (layer.gate && layer.up && layer.gate->type == layer.up->type) {
            ++out.pairs;
            intermediate += static_cast<double>(out.verify_batch) * 3 * layer.gate->rows * 2;
        }
    }
    const double reload =
        static_cast<double>(out.siblings + out.pairs) * out.verify_batch * s.weights.width * 4
        + intermediate;
    return (out.siblings + 2 * out.pairs) * dispatch_us
           + idle_us
           + reload / s.target.bandwidth * 1e6;
}

double
accepted(double alpha, Count tokens) {
    return (1. - std::pow(alpha, static_cast<double>(tokens) + 1.)) / (1. - alpha);
}

void
choose_draft(const Study& s, const Draft& d, Advice& out) {
    double lo = .01, hi = .99;
    for (int i = 0; i < 32; ++i) {
        const double mid = (lo + hi) * .5;
        if (accepted(mid, d.tokens) < d.accepted)
            lo = mid;
        else
            hi = mid;
    }
    out.alpha = (lo + hi) * .5;
    const Weights& w = s.weights;
    const Policy& p = s.policy;
    const double share = w.routed_bytes / std::max(1., w.backbone_bytes + w.routed_bytes);
    const auto trial = [&](Count tokens) {
        const Count batch = columns(s.batch, tokens);
        const double expected = accepted(out.alpha, tokens);
        double scale = 1. + p.dense_scale * tokens;
        if (w.experts && w.active_experts) {
            // Normalize to the ordinary one-token decode measured at this batch.
            const double miss = 1. - static_cast<double>(w.active_experts) / w.experts;
            const double ratio = (1. - std::pow(miss, batch)) / (1. - std::pow(miss, s.batch));
            scale = (1. - share) * (1. + p.moe_scale * tokens) + share * ratio;
        }
        const double cycle =
            s.token_ms * scale
            + (d.block_diffusion ? d.proposal_ms : d.proposal_ms * tokens / d.tokens);
        const double throughput = 1000. * s.batch * expected / std::max(cycle, 1e-9);
        // Keep the published precision as the selection domain (first tie wins).
        out.sweep.push_back(
            {tokens, batch, round_scaled(expected, 1000.), round_scaled(throughput, 100.)}
        );
    };
    for (Count k = 1; k <= p.max_draft_length; ++k)
        trial(k);
    if (d.tokens > p.max_draft_length)
        trial(d.tokens);
    const Trial& best = *std::ranges::max_element(out.sweep, {}, &Trial::throughput);
    const Trial& current = out.sweep[std::min(p.max_draft_length, d.tokens - 1)];
    out.best_tokens = best.tokens;
    out.best_batch = best.verify_batch;
    out.gain = best.throughput / std::max(current.throughput, 1e-6) - 1.;
}
} // namespace

Advice
advise(
    const Study& s,
    std::span<const Tensor> tensors,
    const std::optional<routing::Placement>& offload
) {
    const Policy& p = s.policy;
    const Weights& w = s.weights;
    if (!p.rows_per_block || !s.batch || !(s.target.bandwidth > 0.))
        throw std::invalid_argument("GGUF requires positive block rows, batch and bandwidth");
    if (s.needs_offload() && !offload)
        throw std::invalid_argument("GGUF advice requires an expert placement");
    Advice out;
    const double dispatch =
        std::max(s.target.dispatch_seconds * p.dispatch_steps, p.dispatch_floor_us * 1e-6);
    const Count k = s.draft ? s.draft->tokens : 0;
    out.verify_batch =
        s.generating ? columns(s.batch, k) : columns(s.batch, std::max<Count>(1, s.prompt) - 1);
    const double horizontal = packing(s, tensors, dispatch * 1e6, out);

    std::vector<Change> changes;
    std::vector<double> savings;
    const auto add = [&](Change change, double saved) {
        changes.push_back(change);
        savings.push_back(saved);
    };
    if (k && out.nonlinear_share > p.nonlinear_share) {
        double waste =
            s.draft->cycle_ms
            * 1e3
            * out.nonlinear_share
            * (out.verify_batch <= p.mmvq_max_batch ? p.small_batch_tax : p.large_batch_tax);
        if (s.measured_ms && *s.measured_ms > s.draft->cycle_ms)
            waste = std::min(waste, p.gap_share * ((*s.measured_ms - s.draft->cycle_ms) * 1e3));
        add(Change::Lookup, waste);
    }
    if (out.siblings || out.pairs || horizontal > 0.)
        add(Change::Horizontal, horizontal);
    if (w.ssm_layers) {
        out.ssm_state_bytes = 2.
                              * s.batch
                              * w.ssm_layers
                              * w.ssm_heads
                              * (w.ssm_inner / std::max<Count>(1, w.ssm_heads))
                              * w.ssm_state
                              * 4.;
        out.ssm_intermediate_bytes =
            static_cast<double>(w.ssm_layers) * out.verify_batch * w.ssm_inner * 16.;
        add(Change::Persistent,
            (w.ssm_layers * 4. * dispatch + out.ssm_intermediate_bytes / s.target.bandwidth) * 1e6);
    }
    if (k) {
        choose_draft(s, *s.draft, out);
        if (out.best_tokens != k && out.gain > p.min_gain) {
            const double cycle =
                s.measured_ms.value_or(0.) != 0. ? *s.measured_ms : s.draft->cycle_ms;
            add(Change::DraftLength, cycle * 1e3 * out.gain);
        }
    }
    if (s.needs_offload()) {
        // Preserve the serving report's two-decimal throughput boundary.
        const auto throughput = [&](double duration) {
            return round_scaled(out.verify_batch / std::max(duration, 1e-12), 100.);
        };
        const double naive = std::max(1e-6, throughput(offload->swap_seconds));
        const double hybrid = std::max(naive, throughput(offload->hybrid_seconds));
        const double saved =
            hybrid > naive ? std::max(10., 1e6 * out.verify_batch * (1. / naive - 1. / hybrid))
                           : 25.;
        add(Change::Offload, s.generating ? saved : 0.);
    }
    if (w.mtp_bytes > 0. && (s.external_draft || !k))
        add(Change::Strip, 5.);

    out.floor_ms = !s.generating ? s.prefill_seconds * 1e3
                   : s.draft     ? s.draft->cycle_ms
                                 : s.token_ms;
    const double total = std::accumulate(savings.begin(), savings.end(), 0.);
    out.reference_ms = s.measured_ms.value_or(out.floor_ms + total / 1e3);
    out.headroom_ms = std::max(0., out.reference_ms - out.floor_ms);
    const Waterfall ranking = waterfall(savings, std::max(1., out.headroom_ms * 1e3));
    for (const std::size_t index : ranking.order)
        out.ranked.push_back({changes[index], savings[index], ranking.shares[index]});
    return out;
}
} // namespace proofline::transformation::gguf
