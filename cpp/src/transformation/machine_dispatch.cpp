#include "machine_chain.hpp"
#include "machine_tiles.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>

namespace proofline::transformation::machine {
namespace {

// Only numeric shape literals enter the emitted table. Other observations
// (e.g. those of a projection in the same function) stay in their own domain.
struct Shape {
    std::string tuple;
    bool batched;
    std::vector<compiler::Dimension> axes;
};

std::optional<Shape>
parse_shape(std::string_view text) {
    const auto count = std::ranges::count(text, ',') + 1;
    if (count != 4 && count != 5)
        return {};
    Shape shape{"(", count == 5};
    for (auto i = 0; i < count; ++i) {
        compiler::Dimension axis;
        const auto end = text.data() + text.size();
        const auto [pos, error] = std::from_chars(text.data(), end, axis);
        if (error != std::errc{})
            return {};
        shape.axes.push_back(axis);
        shape.tuple += std::to_string(axis);
        if (i + 1 == count) {
            shape.tuple += ')';
            return pos == end ? std::optional{shape} : std::nullopt;
        }
        if (pos == end || *pos != ',')
            return {};
        shape.tuple += ", ";
        text.remove_prefix(pos - text.data() + 1);
    }
    return {};
}

using Samples = std::map<std::string, std::map<std::string, double>>;

void
observations(std::ostream& out, const Samples& table, const std::string& site) {
    constexpr std::array names{"original", "work", "tiled", "alternate", "reassociate", "memory"};
    const auto row = table.find(site);
    out << '(';
    for (const char* name : names) {
        if (row != table.end() && row->second.contains(name))
            out << row->second.at(name);
        else
            out << "None";
        out << ", ";
    }
    out << ')';
}

std::string
forced(std::string_view name, std::string_view site, bool hardware) {
    if (name == "original")
        return "left";
    if (name == "reassociate" || name == "alternate")
        return "not left";
    if (name == "work")
        return "wl < wr";
    if (name == "memory")
        return "memory_order";
    if (hardware && name == "tiled")
        return "lhs < rhs";
    throw std::invalid_argument(
        std::string(site)
        + ": unknown choice '"
        + std::string(name)
        + "'; available: original, reassociate, work, alternate, memory"
        + (hardware ? ", tiled" : "")
    );
}

bool
emit_requests(std::ostream& out, const Target& target, const std::string& site, bool hardware) {
    const std::string prefix = site + '@';
    std::ostringstream general;
    for (auto it = target.choices.lower_bound(prefix);
         it != target.choices.end() && it->first.starts_with(prefix);
         ++it) {
        if (const auto shape = parse_shape(std::string_view(it->first).substr(prefix.size()))) {
            // Specializations with a known batch precede the general shape.
            (shape->batched ? out : general)
                << (shape->batched ? "    if (batch, m, k, n, p) == " : "    if (m, k, n, p) == ")
                << shape->tuple
                << ":\n        return "
                << forced(it->second, it->first, hardware)
                << "\n";
        }
    }
    out << general.str();
    const auto it = target.choices.find(site);
    if (it == target.choices.end())
        return false;
    out << "    return " << forced(it->second, site, hardware) << "\n";
    return true;
}

bool
emit_observations(
    std::ostream& out,
    const Samples& table,
    const std::string& site,
    std::string_view name
) {
    const std::string prefix = site + '@';
    const auto first = table.lower_bound(prefix);
    const bool shapes = first != table.end() && first->first.starts_with(prefix);
    if (!shapes && !table.contains(site))
        return false;
    if (shapes) {
        out << "    " << name << "_table = {\n";
        for (auto it = first; it != table.end() && it->first.starts_with(prefix); ++it) {
            if (const auto shape = parse_shape(std::string_view(it->first).substr(prefix.size()))) {
                out << "        " << shape->tuple << ": ";
                observations(out, table, it->first);
                out << ",\n";
            }
        }
        out << "    }\n";
    }
    out << "    " << name << " = ";
    if (shapes)
        out << name << "_table.get((batch, m, k, n, p), " << name << "_table.get((m, k, n, p), ";
    observations(out, table, site);
    out << (shapes ? "))\n" : "\n");
    return true;
}

void
emit_tiles(std::ostream& out, const std::vector<Tile>& candidates) {
    out << "(";
    for (const Tile& tile : candidates)
        out
            << '('
            << tile.m
            << ", "
            << tile.n
            << ", "
            << tile.efficiency
            << ", "
            << tile.resident
            << ", "
            << tile.stages
            << "), ";
    out << ')';
}

// Static and shape-dependent source use the same legal schedules. Bake
// resolved instruction geometry and occupancy into literals; deployed
// modules neither consult the compiler nor re-run a GPU occupancy search.
void
emit_gemm(std::ostream& out, const Target& target) {
    const auto domain = tiles(target);
    const auto sms = std::max<std::size_t>(1, target.sms);
    const auto scalar = target.scalar_flops > 0 ? target.scalar_flops : target.peak_flops;
    out
        << "    def gemm(rows: int, inner: int, cols: int) -> tuple[float, int]:\n"
        << "        if not rows or not cols or not batch:\n"
        << "            return 0.0, 0\n"
        << "        width = "
        << target.element_bytes
        << "\n"
        << "        bandwidth = "
        << target.bandwidth
        << "\n"
        << "        cache_rate = "
        << domain.cache_rate
        << "\n"
        << "        scalar = "
        << scalar
        << "\n"
        << "        launch = "
        << target.launch_us
        << "\n"
        << "        depth = "
        << domain.depth
        << "\n"
        << "        sms = "
        << sms
        << "\n"
        << "        scale = width * batch\n"
        << "        a, b, c = scale * rows * inner, scale * inner * cols, scale * rows * cols\n"
        << "        compulsory = a + b + c\n"
        << "        outputs = batch * rows * cols\n"
        << "        if rows == 1 or cols == 1 or inner <= 1:\n"
        << "            seconds = max(2 * outputs * inner / scalar, compulsory / bandwidth)\n"
        << "            return launch + 1e6 * seconds, 0\n";
    if (domain.cache_capacity > 0.) {
        const double tile = std::max(domain.cache_capacity / target.element_bytes, 1.);
        out
            << "        cache_bound = max(compulsory, "
            << std::sqrt(2.)
            << " * (outputs * inner) * width / "
            << std::sqrt(tile)
            << ")\n";
    } else {
        out << "        cache_bound = float('inf')\n";
    }
    if (domain.short_k.empty()) {
        out << R"py(        requested = c * (2 * inner + 1)
        seconds = max(min(requested, cache_bound) / bandwidth, requested / cache_rate,
                      2 * outputs * inner / scalar)
        return launch + 1e6 * seconds, 0
)py";
        return;
    }
    out
        << "        peak = "
        << target.peak_flops
        << "\n"
        << "        split_depth = "
        << domain.split_depth
        << "\n"
        << "        split_output = "
        << domain.split_output
        << "\n"
        << "        max_split_waves = "
        << domain.max_split_waves
        << "\n"
        << "        workspace_limit = "
        << domain.workspace_limit
        << "\n"
        << "        splits = (1, ";
    for (const auto split : domain.splits)
        out << split << ", ";
    out << ")\n        tiles = ";
    emit_tiles(out, domain.short_k);
    out << " if inner <= depth else ";
    emit_tiles(out, domain.long_k);
    out << R"py(
        fastest, storage = float('inf'), 0
        for split in splits:
            workspace, spill, reduction = 0, 0, 0.0
            if split > 1:
                if rows * cols <= split_output or inner % depth or inner < split * split_depth:
                    continue
                workspace = outputs * split * max(4, width)
                spill = workspace if workspace > workspace_limit else 0
                reduction = launch * 1e-6 + max(outputs * (split - 1) / scalar,
                                                 (c + spill) / bandwidth,
                                                 (workspace + c) / cache_rate)
                if reduction >= fastest:
                    continue
            steps = (inner + split * depth - 1) // (split * depth)
            wave = 2 * sms * steps * depth / peak
            for bm, bn, efficiency, resident, stages in tiles:
                mt, nt = (rows + bm - 1) // bm, (cols + bn - 1) // bn
                grid = batch * mt * nt / sms
                if split > 1 and grid > max_split_waves:
                    continue
                waves = (batch * mt * nt * split + sms - 1) // sms
                compute = wave * waves * bm * bn / efficiency
                if compute + reduction >= fastest:
                    continue
                requested = a * nt + b * mt + c
                l2 = (requested - c + workspace if split > 1 else requested) / cache_rate
                if l2 + reduction >= fastest:
                    continue
                dram = min(requested, cache_bound)
                if split > 1:
                    dram = dram - c + spill
                fill, span = 1.0, 0.0
)py";
    const double inflight = target.bandwidth * target.dram_seconds / sms;
    if (inflight > 0) {
        out
            << "                blocks = grid * split\n"
            << "                panel = (rows / mt + cols / nt) * min(inner, depth) * width\n"
            << "                active = stages * panel * min(blocks, resident) / "
            << inflight
            << "\n"
            << "                floor = "
            << domain.bandwidth_floor
            << " * min(1.0, blocks)\n"
            << "                fill = min(1.0, max(floor, active))\n"
            << "                streams = stages if rows <= "
            << domain.panel_rows
            << " else 1\n"
            << "                span = steps * "
            << target.dram_seconds
            << " / (streams * max(1.0, grid))\n";
    }
    out << R"py(                seconds = max(compute, l2, dram / (bandwidth * fill), span) + reduction
                if seconds < fastest:
                    fastest, storage = seconds, workspace
        return launch + 1e6 * fastest, storage
)py";
}

} // namespace

bool
chain_has_profile(const Target* target, const std::string& site) {
    if (!target)
        return false;
    const std::string prefix = site + '@';
    const auto applies = [&](const auto& table) {
        const auto first = table.lower_bound(prefix);
        return table.contains(site) || (first != table.end() && first->first.starts_with(prefix));
    };
    return applies(target->choices)
           || applies(target->measurements)
           || applies(target->peak_measurements);
}

std::optional<std::string>
chain_predicate(
    const Target* target,
    const std::string& site,
    const rewrites::RewritePolicy& policy,
    bool left
) {
    const bool hardware = target && target->peak_flops > 0 && target->bandwidth > 0;
    if (!chain_has_profile(target, site)) {
        if (hardware)
            return "";
        if (target && (target->objective == Objective::Memory || target->memory_budget))
            return std::nullopt;
        // Batch multiplicity cancels for non-empty batches. Preserve the
        // source on ties, including zero-sized batches.
        return left ? "batch and m * n * (k + p) > k * p * (m + n)"
                    : "batch and m * n * (k + p) < k * p * (m + n)";
    }

    // The interval solver takes the earliest split on ties. Whether that
    // tree is the alternative is the only arithmetic needed for a work pin
    // or a measured work-specific row.
    const std::string work = left ? "not batch or m * n * (k + p) >= k * p * (m + n)"
                                  : "batch and m * n * (k + p) < k * p * (m + n)";
    std::string predicate;
    if (const auto pin = target->choices.find(site); pin != target->choices.end()) {
        const auto& request = pin->second;
        if (request == "work")
            predicate = work;
        else if (request == "alternate" || request == "reassociate")
            predicate = "True";
        else if (request == "memory" && !hardware)
            return std::nullopt;
        else
            (void)forced(request, site, hardware);
    } else {
        const auto generic = [&](const Samples& samples) -> std::optional<double> {
            const auto row = samples.find(site);
            if (row == samples.end() || !row->second.contains("reassociate"))
                return {};
            return row->second.at("reassociate");
        };
        // The native selector applies concrete observations before the
        // generic alias and includes dispatch cost and the memory objective.
        const auto wins = [&](const char* name) {
            Variant alternate{name};
            alternate.measured_us = generic(target->measurements);
            alternate.measured_peak_bytes = generic(target->peak_measurements);
            const auto decision = choose(*target, site, {{"original"}, alternate});
            if ((target->objective == Objective::Memory || target->memory_budget)
                && (!peak(decision.variants.front()) || !peak(decision.variants.back())))
                return false;
            return decision.selected != 0;
        };
        const bool arithmetic = wins("work");
        const bool other = wins("alternate") && (!hardware || wins("tiled"));
        if (arithmetic && other)
            predicate = "True";
        else if (arithmetic || other)
            predicate = arithmetic ? work : "not (" + work + ")";
    }
    const std::string prefix = site + '@';
    std::set<std::string> keys;
    const auto collect = [&](const auto& table) {
        for (auto it = table.lower_bound(prefix);
             it != table.end() && it->first.starts_with(prefix);
             ++it)
            keys.insert(it->first.substr(prefix.size()));
    };
    collect(target->choices);
    collect(target->measurements);
    collect(target->peak_measurements);
    std::array<std::array<std::string, 2>, 2> rows;
    for (const auto& key : keys) {
        const auto shape = parse_shape(key);
        if (!shape)
            continue;
        const bool selected = price_profile_shape(*target, site, policy, left, shape->axes);
        auto& row = rows[shape->batched][selected];
        if (!row.empty())
            row += ", ";
        row += shape->tuple;
    }
    // Apply the less-specific key first, then let an explicit batch win.
    // Constant membership tests compile to a single frozen lookup table.
    for (int batched : {0, 1}) {
        const std::string key = batched ? "(batch, m, k, n, p)" : "(m, k, n, p)";
        const auto& [keep, change] = rows[batched];
        if (!keep.empty() && !predicate.empty()) {
            const std::string miss = key + " not in {" + keep + "}";
            predicate = predicate == "True" ? miss : miss + " and (" + predicate + ")";
        }
        if (!change.empty() && predicate != "True") {
            const std::string hit = key + " in {" + change + "}";
            predicate = predicate.empty() ? hit : hit + " or (" + predicate + ")";
        }
    }
    return predicate;
}

std::string
chain_dispatch(std::string_view name, const Target* target, std::string_view site) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    const bool hardware =
        target && target->peak_flops > 0 && target->bandwidth > 0 && target->element_bytes;
    const std::string key(site);
    const bool specialized = chain_has_profile(target, key);
    const bool memory = target && target->objective == Objective::Memory;
    const bool constrained = target && target->memory_budget;
    if (hardware)
        out
            << "from functools import lru_cache as "
            << name
            << "_cache\n\n"
            << '@'
            << name
            << "_cache(maxsize=256)\n";
    out
        << "def "
        << name
        << "(m: int, k: int, n: int, p: int, left: bool, batch: int = 1) -> bool:\n"
        << "    wl, wr = batch * m * n * (k + p), batch * k * p * (m + n)\n";
    if (!hardware && !memory && !constrained && !specialized) {
        out << "    return left if wl == wr else wl < wr\n";
        return out.str();
    }
    if (hardware) {
        emit_gemm(out, *target);
        out << R"py(    a, sa = gemm(m, k, n)
    b, sb = gemm(m, n, p)
    c, sc = gemm(k, n, p)
    d, sd = gemm(m, k, p)
    lhs, rhs = a + b, c + d
)py";
    } else {
        out << "    lhs, rhs = wl, wr\n";
    }
    out
        << "    lhs_peak = batch * "
        << target->element_bytes
        << " * m * n"
        << (hardware ? " + max(sa, sb)" : "")
        << "\n"
        << "    rhs_peak = batch * "
        << target->element_bytes
        << " * k * p"
        << (hardware ? " + max(sc, sd)" : "")
        << "\n"
        << "    if lhs_peak == rhs_peak:\n"
        << "        memory_order = left if lhs == rhs else lhs < rhs\n"
        << "    else:\n"
        << "        memory_order = lhs_peak < rhs_peak\n";
    if (emit_requests(out, *target, key, hardware))
        return out.str();
    const bool timed = emit_observations(out, target->measurements, key, "times");
    const bool measured =
        (memory || constrained) && emit_observations(out, target->peak_measurements, key, "peaks");
    if (timed || measured) {
        // A metric for a concrete alternative wins over its generic alias.
        // On ties the interval DP chooses the earliest split (right tree).
        out << "    index = 1 if (wr <= wl if left else wl < wr) else ";
        if (hardware)
            out << "2 if (rhs <= lhs if left else lhs < rhs) else ";
        out << R"py(3
    def resolve(row):
        original, alternate = row[0], row[index]
        if alternate is None:
            alternate = row[4]
        if memory_order == left:
            if original is None:
                original = row[5]
        elif alternate is None:
            alternate = row[5]
        return original, alternate
)py";
    }
    if (memory || constrained) {
        out << "    current, other = (lhs_peak, rhs_peak) if left else (rhs_peak, lhs_peak)\n";
        if (measured)
            out
                << "    ref, alt = resolve(peaks)\n"
                << "    current = current if ref is None else ref\n"
                << "    other = other if alt is None else alt\n";
        if (memory)
            out << "    if current != other:\n";
        else
            out
                << "    if current != other and max(current, other) > "
                << *target->memory_budget
                << ":\n";
        out << "        return (not left) if other < current else left\n";
    }
    if (timed)
        out
            << "    before, after = resolve(times)\n"
            << "    if before is not None and after is not None:\n"
            << "        return (not left) if after + "
            << target->dispatch_us
            << " < before else left\n";
    if (hardware) {
        out << "    before, after = (lhs, rhs) if left else (rhs, lhs)\n";
        if (target->minimum_gain && !memory) {
            if (constrained)
                out << "    if current <= " << *target->memory_budget << ":\n    ";
            out << "    before *= " << 1. - target->minimum_gain << "\n";
        }
        out
            << "    return (not left) if after + "
            << target->dispatch_us
            << " < before else left\n";
    } else {
        if (memory || constrained)
            out
                << "    if wl == wr and lhs_peak != rhs_peak:\n"
                << "        return lhs_peak < rhs_peak\n";
        out << "    return left if wl == wr else wl < wr\n";
    }
    return out.str();
}

} // namespace proofline::transformation::machine
