#include "proofline/transformation/projection_study.hpp"

#include "proofline/decimal.hpp"
#include "proofline/roofline.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace proofline::transformation::projection::detail {
namespace {
std::int64_t
budget(double extent) {
    // Outward quantization is part of the exact rational certificate.
    const double bits = std::ceil(std::log2(std::max(1., extent)) * scale);
    if (!std::isfinite(bits))
        throw std::invalid_argument("Non-finite HBL capacity");
    return static_cast<std::int64_t>(bits);
}

struct Nest {
    const Problem& problem;
    std::string axes, free;
    Axes projections;
    std::vector<double> atoms, limits;
    double compulsory_words{}, iterations{1.}, total_work{1.};

    explicit Nest(const Problem& input)
        : problem(input) {
        if (input.operands.empty())
            throw std::invalid_argument("Empty contraction");
        for (const auto& operand : problem.operands) {
            if (operand.empty())
                throw std::invalid_argument("Empty tensor subscript");
            for (char axis : operand) {
                if (axes.contains(axis))
                    continue;
                axes.push_back(axis);
                const double extent = problem.dimensions.at(axis);
                if (!(extent >= 1 && std::isfinite(extent) && std::floor(extent) == extent))
                    throw std::invalid_argument("Expected a positive integer index extent");
                total_work *= extent;
                if (!problem.atomic.contains(axis)) {
                    free.push_back(axis);
                    iterations *= extent;
                    limits.push_back(std::log2(extent));
                }
            }
        }
        for (char axis : problem.atomic)
            if (!axes.contains(axis))
                throw std::invalid_argument("Unknown atomic dimension");
        for (std::size_t i = 0; i < problem.output.size(); ++i)
            if (!axes.contains(problem.output[i]) || problem.output.find(problem.output[i]) != i)
                throw std::invalid_argument("Unknown or duplicate output dimension");
        if (axes.size() > problem.output.size())
            total_work *= 2;
        for (const auto& operand : problem.operands)
            project(operand);
        if (!problem.output.empty())
            project(problem.output);
    }

    void
    project(const std::string& subscript) {
        // A diagonal still occupies its rectangular backing tensor. Each
        // index, however, constrains the projection only once.
        double words = 1, atomic = 1;
        for (char axis : subscript)
            words *= problem.dimensions.at(axis);
        for (char axis : axes)
            if (problem.atomic.contains(axis) && subscript.contains(axis))
                atomic *= problem.dimensions.at(axis);
        compulsory_words += words;
        atoms.push_back(atomic);
        auto& row = projections.emplace_back();
        for (std::size_t i = 0; i < free.size(); ++i)
            if (subscript.contains(free[i]))
                row.push_back(i);
    }

    double
    pebble_bound(double words, const Prices& pricing) const {
        const auto dual = std::span(pricing.dual).first(atoms.size());
        const double alpha = std::accumulate(dual.begin(), dual.end(), 0.);
        if (alpha <= 1e-12)
            return 0;
        double log_volume = 0;
        for (std::size_t j = 0; j < atoms.size(); ++j) {
            const double s = dual[j];
            if (s > 0)
                log_volume += s * std::log((3. * words * s) / (alpha * atoms[j]));
        }
        for (std::size_t i = 0; i < free.size(); ++i)
            log_volume += pricing.dual[atoms.size() + i] * std::log(problem.dimensions.at(free[i]));
        const double volume = std::exp(std::min(log_volume, 700.));
        return words * std::max(0., iterations / std::max(volume, 1.) - 1.);
    }

    std::vector<double>
    tile_hint(
        double words,
        const std::vector<std::int64_t>& capacities,
        const Prices& pricing,
        const Search& search
    ) const {
        const auto dual = std::span(pricing.dual).first(atoms.size());
        const double active =
            std::max(1., static_cast<double>(std::ranges::count_if(dual, [](double v) {
                         return v > 0;
                     })));
        double resize = 1.;
        std::vector<double> budgets;
        for (std::size_t j = 0; j < atoms.size(); ++j) {
            const double cap = std::log2(std::max(1., words / (active * atoms[j])));
            budgets.push_back(cap);
            if (capacities[j] > 0)
                resize = std::min(resize, cap / (static_cast<double>(capacities[j]) / scale));
        }
        std::vector<double> tiles;
        for (std::size_t i = 0; i < free.size(); ++i)
            tiles.push_back(std::min(limits[i], pricing.primal[i] / scale * resize));
        tiles = discovery::balance_tiles(
            std::move(tiles),
            limits,
            projections,
            budgets,
            search.fill_rounds,
            search.balance_rounds,
            search.tolerance
        );
        for (std::size_t i = 0; i < tiles.size(); ++i) {
            const double extent = problem.dimensions.at(free[i]);
            const double v = std::exp2(tiles[i]);
            tiles[i] = v >= extent
                           ? extent
                           : std::min(extent, std::exp2(decimal::round_scaled(std::log2(v), 1.)));
        }
        return tiles;
    }
};
} // namespace

Study
evaluate(const Problem& input, const Target& target, const Search& search, const Price& price) {
    const Nest nest(input);
    const auto& machine = target.machine;
    if (!(machine.element_bytes > 0
          && machine.throughput > 0
          && machine.bandwidth > 0
          && machine.step_seconds >= 0))
        throw std::invalid_argument("Invalid HBL target");
    const auto axes = nest.free.size();
    const auto rows = nest.projections.size();
    Study result{};
    result.free_axes = nest.free;
    result.projections = nest.projections;
    result.compulsory = nest.compulsory_words * machine.element_bytes;
    result.work = nest.total_work;
    Axes capped = nest.projections;
    for (std::size_t i = 0; i < axes; ++i)
        capped.push_back({i});
    if (axes)
        price(axes, nest.projections, std::vector<std::int64_t>(rows, 1), search.pivot_limit);
    for (const double bytes : target.bytes) {
        if (!(bytes > 0 && std::isfinite(bytes)))
            throw std::invalid_argument("Invalid HBL memory level");
        const double words = std::max(1., bytes / std::max(machine.element_bytes, 0.5));
        const bool exceeds =
            std::ranges::any_of(nest.atoms, [&](double atom) { return atom > words; });
        Level& level =
            result.levels.emplace_back(Level{bytes, words, result.compulsory, 0, exceeds, {}});
        if (!axes)
            continue;
        std::vector<std::int64_t> capacities;
        for (double atom : nest.atoms)
            capacities.push_back(budget(3. * words / atom));
        for (char axis : nest.free)
            capacities.push_back(budget(input.dimensions.at(axis)));
        const Prices pricing = price(axes, capped, capacities, search.pivot_limit);
        level.objective = pricing.objective / scale;
        if (!exceeds)
            level.minimum_io = std::max(
                level.minimum_io,
                nest.pebble_bound(words, pricing) * machine.element_bytes
            );
        level.tiles = nest.tile_hint(words, capacities, pricing, search);
    }
    // Preserve the published two-decimal byte resolution of the fitted ceiling.
    const double hbm = decimal::round_scaled(result.levels.back().minimum_io, 100.);
    const auto bound = roofline::evaluate(
        result.work,
        hbm,
        1,
        std::max(machine.throughput, 1.),
        std::max(machine.bandwidth, 1.),
        machine.step_seconds
    );
    result.compute_seconds = bound.compute;
    result.memory_seconds = bound.memory;
    result.floor_seconds = bound.seconds;
    result.binding = bound.serial == bound.seconds   ? Binding::Launch
                     : bound.memory == bound.seconds ? Binding::Memory
                                                     : Binding::Compute;
    if (search.exact_operand_limit)
        result.paths = discovery::contract(
            input.operands,
            input.output,
            input.dimensions,
            machine,
            input.operands.size() <= *search.exact_operand_limit
        );
    return result;
}
} // namespace proofline::transformation::projection::detail
