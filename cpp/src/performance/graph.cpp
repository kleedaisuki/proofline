#include "proofline/graph.hpp"
#include "proofline/roofline.hpp"
#include "proofline/topology.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace proofline::graph {
namespace {

// Keep small activation terms when a trace also contains very large contractions.
struct Sum {
    double hi{};
    double lo{};

    void
    add(double x) noexcept {
        const double next = hi + x;
        lo += hi >= x ? (hi - next) + x : (x - next) + hi;
        hi = next;
    }

    [[nodiscard]] double
    value() const noexcept {
        return hi + lo;
    }
};

struct Depth {
    double forward{};
    double backward{};

    void
    join(Depth other) noexcept {
        forward = std::max(forward, other.forward);
        backward = std::max(backward, other.backward);
    }

    void
    append(const Costs& c) noexcept {
        forward += c.steps;
        backward += c.gradient_input ? c.gradient_steps : 0.;
    }
};

// Callers constructing graphs directly may supply sparse IDs and any insertion
// order. Resolve them only when the fast path (dense ID, topological order) fails.
Depth
unordered_depth(std::span<const Node> nodes) {
    const topology::Order order = topology::resolve(nodes);
    std::vector<Depth> depth(nodes.size());
    Depth longest;
    for (const std::size_t i : order.order) {
        for (const std::size_t parent : order.parents[i]) {
            depth[i].join(depth[parent]);
        }
        depth[i].append(nodes[i].costs);
        longest.join(depth[i]);
    }
    return longest;
}

Depth
critical_depth(std::span<const Node> nodes) {
    // Reversing every edge preserves path weights. Compute both the forward
    // and activation-gradient longest paths together, without a transpose.
    std::vector<Depth> depth(nodes.size());
    Depth longest;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const Node& node = nodes[i];
        if (node.id != static_cast<Id>(i)) {
            return unordered_depth(nodes);
        }
        for (const Id parent : node.parents) {
            if (parent < 0 || parent >= node.id) {
                return unordered_depth(nodes);
            }
            depth[i].join(depth[static_cast<std::size_t>(parent)]);
        }
        depth[i].append(node.costs);
        longest.join(depth[i]);
    }
    return longest;
}

bool
valid(double x) noexcept {
    return x >= 0. && std::isfinite(x);
}

void
check_node(const Node& node) {
    const Costs& c = node.costs;
    if (!(valid(c.work)
          && valid(c.dx)
          && valid(c.dw)
          && valid(c.traffic)
          && valid(c.store_traffic)
          && valid(c.remat_traffic)
          && valid(c.tiled_traffic)
          && valid(c.tiled_backward)
          && valid(c.saved_bytes)
          && valid(c.recompute_work)
          && valid(c.steps)
          && valid(c.gradient_steps))) {
        throw std::invalid_argument(
            "DAG node "
            + std::to_string(node.id)
            + " requires finite nonnegative work, bytes and steps"
        );
    }
}

} // namespace

Plan::Plan(
    std::span<const Node> nodes,
    Boundary boundary,
    StorageScale scale,
    std::span<const double> parameter_reads
) {
    if (!valid(scale.weights)
        || scale.weights == 0.
        || !valid(scale.activations)
        || scale.activations == 0.
        || (!parameter_reads.empty() && parameter_reads.size() != nodes.size())) {
        throw std::invalid_argument("invalid DAG storage scale or parameter read dimensions");
    }
    boundary.inputs *= scale.activations;
    boundary.parameters *= scale.weights;
    boundary.outputs *= scale.activations;
    boundary_ = boundary;
    if (!valid(boundary.inputs) || !valid(boundary.outputs) || !valid(boundary.parameters)) {
        throw std::invalid_argument("DAG boundary byte counts must be finite and nonnegative");
    }
    const Depth depth = critical_depth(nodes);
    stages_.reserve(nodes.size());
    Sum work, backward, persistent_backward, traffic, store, remat;
    Sum forward_excess, store_excess, remat_excess;
    double max_forward = 0.;
    double max_store = 0.;
    double max_persistent_backward = 0.;
    bool any_dx = false;
    bool any_dw = false;
    for (const Node& node : nodes) {
        check_node(node);
        const std::size_t index = stages_.size();
        Costs& c = stages_.emplace_back(node.costs);
        if (scale.weights != 1. || scale.activations != 1.) {
            const double weights = parameter_reads.empty() ? 0. : parameter_reads[index];
            if (!valid(weights)) {
                throw std::invalid_argument(
                    "invalid DAG parameter bytes at node " + std::to_string(node.id)
                );
            }
            const double gradients = c.gradient_parameter ? weights : 0.;
            c.traffic = scale.bytes(c.traffic, weights);
            c.tiled_traffic = scale.bytes(c.tiled_traffic, weights);
            c.store_traffic = scale.bytes(c.store_traffic, gradients);
            c.remat_traffic = scale.bytes(c.remat_traffic, gradients);
            c.tiled_backward = scale.bytes(c.tiled_backward, gradients);
            c.saved_bytes *= scale.activations;
        }
        work.add(c.work);
        backward.add(c.dx + c.dw);
        persistent_backward.add((c.gradient_input ? c.dx : 0.) + c.dw);
        traffic.add(c.traffic);
        store.add(c.store_traffic);
        remat.add(c.remat_traffic);
        if (c.tiled_traffic > c.traffic) {
            forward_excess.add(c.tiled_traffic - c.traffic);
            max_forward = std::max(max_forward, c.tiled_traffic);
        }
        if (c.tiled_backward > c.store_traffic) {
            store_excess.add(c.tiled_backward - c.store_traffic);
            max_store = std::max(max_store, c.tiled_backward);
        }
        if (c.tiled_backward > c.traffic) {
            max_persistent_backward = std::max(max_persistent_backward, c.tiled_backward);
        }
        remat_excess.add(std::max(0., c.tiled_backward - c.remat_traffic));
        any_dx |= c.gradient_input;
        any_dw |= c.dw > 0.;
    }
    forward_work_ = work.value();
    backward_work_ = backward.value();
    persistent_backward_work_ = persistent_backward.value();
    forward_steps_ = depth.forward;
    backward_steps_ = std::max(depth.backward, any_dw ? 1. : 0.);
    forward_traffic_ = traffic.value();
    store_traffic_ = store.value();
    remat_traffic_ = remat.value();

    const double edges = boundary.inputs + boundary.outputs;
    const double full = edges + boundary.parameters;
    const auto forward = forward_traffic(
        edges,
        boundary.parameters,
        forward_traffic_,
        forward_excess.value(),
        max_forward
    );
    forward_compulsory_ = forward.compulsory;
    forward_minimum_ = forward.minimum;
    const double gradients = boundary.outputs + boundary.parameters;
    remat_compulsory_ = forward_compulsory_ + gradients + (any_dx ? boundary.inputs : 0.);
    const double backward_base = forward_minimum_ + boundary.parameters;
    store_minimum_ = std::max({2. * full, backward_base + store_excess.value(), max_store});
    remat_minimum_ = std::max({remat_compulsory_, backward_base + remat_excess.value(), max_store});

    // Persistence treats intermediate traffic as internal, keeping the most
    // expensive tile spill rather than summing each stage's excess.
    const bool first_dx = !nodes.empty() && nodes.front().costs.gradient_input;
    persistent_forward_ = std::max(full, max_forward);
    persistent_train_ = std::max(
        full + gradients + (first_dx ? boundary.inputs : 0.),
        max_forward + max_persistent_backward
    );
}

Estimate
Plan::evaluate(const Machine& machine, Phase phase) const {
    const auto [f, bw, tau, dispatch] = machine;
    if (!(valid(f) && f > 0. && valid(bw) && bw > 0. && valid(tau) && valid(dispatch))) {
        throw std::invalid_argument(
            "DAG requires positive finite throughput and bandwidth, and finite nonnegative step "
            "and dispatch time"
        );
    }
    const bool train = phase == Phase::TrainRemat || phase == Phase::TrainStore;
    const bool persistent = phase == Phase::PersistentForward || phase == Phase::PersistentTrain;
    Estimate result;
    Sum forward_time, backward_time, checkpoint_time;
    double remat_work = backward_work_;
    for (const Costs& c : stages_) {
        forward_time.add(
            roofline::evaluate(c.work, std::max(c.traffic, c.tiled_traffic), c.steps, f, bw, tau)
                .seconds
        );
        const bool gradients = c.gradient_input || c.gradient_parameter;
        if (!persistent && c.saved_bytes > 0. && c.recompute_work > 0. && gradients) {
            const double store = 2. * c.saved_bytes / bw;
            const double recompute = c.recompute_work / f;
            if (recompute < store) {
                ++result.preferred_recomputations;
                remat_work += c.recompute_work;
            }
            checkpoint_time.add(std::min(store, recompute));
        }
        if (train) {
            const double traffic = phase == Phase::TrainStore
                                       ? std::max(c.store_traffic, c.tiled_backward)
                                       : c.remat_traffic;
            backward_time.add(
                roofline::evaluate(
                    c.dx + c.dw,
                    traffic,
                    gradients ? c.gradient_steps : 0.,
                    f,
                    bw,
                    tau
                )
                    .seconds
            );
        } else if (phase == Phase::PersistentTrain) {
            backward_time.add(
                roofline::evaluate(
                    (c.gradient_input ? c.dx : 0.) + c.dw,
                    c.remat_traffic,
                    c.gradient_steps,
                    f,
                    bw,
                    tau
                )
                    .seconds
            );
        }
    }
    result.forward_work = forward_work_;
    result.backward_work = backward_work_;
    result.forward_steps = forward_steps_;
    result.backward_steps = backward_steps_;
    result.forward_floor =
        roofline::evaluate(forward_work_, forward_minimum_, forward_steps_, f, bw, tau).seconds;
    result.forward_stages = forward_time.value();
    result.forward_eager = result.forward_stages + double(stages_.size()) * dispatch;
    result.work = forward_work_;
    result.steps = forward_steps_ + (train ? backward_steps_ : 0.);
    result.stage_traffic = forward_traffic_;
    result.stages = result.forward_stages;
    const double full = boundary_.inputs + boundary_.outputs + boundary_.parameters;
    switch (phase) {
    case Phase::Forward:
        result.compulsory = forward_compulsory_;
        result.minimum_io = forward_minimum_;
        break;
    case Phase::TrainStore:
        result.work += backward_work_;
        result.compulsory = 2. * full;
        result.minimum_io = store_minimum_;
        result.stage_traffic += store_traffic_;
        break;
    case Phase::TrainRemat:
        result.work += remat_work;
        result.compulsory = remat_compulsory_;
        result.minimum_io = remat_minimum_;
        result.stage_traffic += remat_traffic_;
        result.stages += checkpoint_time.value();
        break;
    case Phase::PersistentForward:
        result.minimum_io = result.compulsory = persistent_forward_;
        result.steps = stages_.empty() ? 0. : 1.;
        break;
    case Phase::PersistentTrain:
        result.work += persistent_backward_work_;
        result.minimum_io = result.compulsory = persistent_train_;
        result.steps = stages_.empty() ? 0. : 2.;
        break;
    }
    result.stages += backward_time.value();
    const roofline::Bound floor =
        roofline::evaluate(result.work, result.minimum_io, result.steps, f, bw, tau);
    result.compute_seconds = floor.compute;
    result.memory_seconds = result.compulsory / bw;
    result.tiled_seconds = floor.memory;
    result.serial_seconds = floor.serial;
    result.floor = floor.seconds;
    if (!persistent) {
        result.stages = std::max(result.stages, result.floor);
    }
    if (!std::isfinite(result.stages) || !std::isfinite(result.floor)) {
        throw std::overflow_error("DAG estimate exceeds finite precision");
    }
    return result;
}

std::vector<Estimate>
Plan::sweep(std::span<const Machine> machines, Phase phase) const {
    std::vector<Estimate> results;
    results.reserve(machines.size());
    for (const Machine& machine : machines) {
        results.push_back(evaluate(machine, phase));
    }
    return results;
}

double
gemm_io(
    double m,
    double n,
    double k,
    double batch,
    double element_bytes,
    double compulsory,
    double fast_bytes
) noexcept {
    if (m <= 0. || n <= 0. || k <= 0. || batch <= 0.) {
        return compulsory;
    }
    const double tile = std::max(fast_bytes / std::max(element_bytes, 1.), 1.);
    const double work = batch * m * n * k;
    return std::max(compulsory, std::sqrt(2.) * work * element_bytes / std::sqrt(tile));
}

double
sdpa_io(
    double heads,
    double queries,
    double keys,
    double dimension,
    double element_bytes,
    double compulsory,
    double fast_bytes,
    bool causal
) noexcept {
    if (fast_bytes <= 0. || keys * dimension * element_bytes <= fast_bytes) {
        return compulsory;
    }
    const double transfers = (causal ? 2. : 4.)
                             * heads
                             * queries
                             * keys
                             * (dimension * dimension)
                             * (element_bytes * element_bytes)
                             / fast_bytes;
    return std::max(compulsory, transfers);
}
} // namespace proofline::graph
