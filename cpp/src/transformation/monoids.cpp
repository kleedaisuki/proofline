#include "proofline/monoids.hpp"
#include "proofline/roofline.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace proofline::monoids {
namespace {
double
size_in_bytes(const Shape& shape, const Axes& axes, double width) {
    double size = width;
    for (std::size_t axis : axes) {
        size *= shape.at(axis);
    }
    if (!std::isfinite(size)) {
        throw std::overflow_error("indexed tensor byte size exceeds finite range");
    }
    return size;
}

void
positive(double value) {
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument("expected positive finite dimensions, widths and rates");
    }
}

void
nonnegative(double value) {
    if (!std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument("expected nonnegative finite work and traffic");
    }
}
} // namespace

std::vector<Traffic>
evaluate(const TrafficPlan& plan, std::span<const Shape> shapes, double bytes_per_element) {
    positive(bytes_per_element);
    if (plan.intermediates.size() != plan.consumers.size()) {
        throw std::invalid_argument("one consumer count required per intermediate");
    }
    std::vector<Traffic> result;
    result.reserve(shapes.size());
    for (const Shape& shape : shapes) {
        for (double size : shape)
            positive(size);
        Traffic& row = result.emplace_back();
        row.output_bytes = size_in_bytes(shape, plan.output, bytes_per_element);
        for (const auto& accesses : plan.inputs) {
            double largest = 0;
            for (const Axes& access : accesses) {
                largest = std::max(largest, size_in_bytes(shape, access, bytes_per_element));
            }
            row.input_bytes += largest;
        }
        row.intermediate_bytes.reserve(plan.intermediates.size());
        for (std::size_t i = 0; i < plan.intermediates.size(); ++i) {
            const double size = size_in_bytes(shape, plan.intermediates[i], bytes_per_element);
            row.intermediate_bytes.push_back(size);
            // Materializing a producer costs one write plus a read for each incoming use.
            row.extra_bytes += size * (1.0 + static_cast<double>(plan.consumers[i]));
        }
        nonnegative(row.input_bytes + row.output_bytes + row.extra_bytes);
    }
    return result;
}

std::vector<Cut>
checkpoint_costs(
    const Reduction& r,
    std::span<const Branch> branches,
    std::span<const Boundary> boundaries,
    double throughput,
    double bandwidth
) {
    positive(throughput);
    positive(bandwidth);
    positive(r.length);
    positive(r.input_bytes);
    positive(r.output_bytes);
    positive(r.element_bytes);
    positive(r.summary_bytes_per_row);
    positive(r.accumulator_bytes);
    nonnegative(r.materialized_bytes);
    nonnegative(r.work_per_cell);
    nonnegative(r.work_per_accumulation);
    double full = 0, summary = 0, work = 0;
    for (const Branch& branch : branches) {
        positive(branch.rows);
        nonnegative(branch.accumulators);
        nonnegative(branch.score_work);
        const double cells = r.length * branch.rows;
        full += cells * r.element_bytes * 2;
        summary +=
            r.summary_bytes_per_row * branch.rows + r.accumulator_bytes * branch.accumulators;
        work += branch.score_work
                + cells * r.work_per_cell
                + branch.accumulators * r.length * r.work_per_accumulation;
    }
    full = std::max({full, summary, r.materialized_bytes});
    nonnegative(full);
    nonnegative(work);
    // A boundary is a linear combination of tensor transfers and replay work.
    // The calling policy owns candidate generation, ordering and selection.
    std::vector<Cut> cuts;
    cuts.reserve(boundaries.size());
    for (const Boundary& b : boundaries) {
        positive(b.input_moves);
        positive(b.output_moves);
        nonnegative(b.intermediate_moves);
        nonnegative(b.summary_moves);
        positive(b.work_passes);
        nonnegative(b.replay_passes);
        const double traffic = b.input_moves * r.input_bytes
                               + b.output_moves * r.output_bytes
                               + b.intermediate_moves * full
                               + b.summary_moves * summary;
        const double replay = b.replay_passes * work;
        const double total_work = b.work_passes * work + replay;
        nonnegative(traffic);
        nonnegative(total_work);
        const auto bound = roofline::evaluate(total_work, traffic, 0, throughput, bandwidth, 0);
        positive(bound.seconds);
        cuts.push_back(Cut{traffic, replay, bound.memory, bound.compute, bound.seconds});
    }
    return cuts;
}
} // namespace proofline::monoids
