#include "proofline/layout.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>

namespace proofline::layout {
namespace {
constexpr Bytes maximum = std::numeric_limits<Bytes>::max();

Bytes
multiply(Bytes a, Bytes b) {
    if (b && a > maximum / b)
        throw std::overflow_error("layout byte count exceeds 64 bits");
    return a * b;
}

Bytes
allocation(Tile t) {
    if (!t.rows
        || !t.cols
        || t.stride < t.cols
        || !t.element
        || !t.width
        || t.width % t.element
        || t.width / t.element > t.cols)
        throw std::invalid_argument("invalid layout tile or vector width");
    return multiply(multiply(t.rows, t.stride), t.element);
}

// Bits below base remain unchanged. Bits at and above base + bits select
// a block; a swizzle only permutes addresses within that block.
struct Permutation {
    Bytes mask = 0;
    unsigned shift = 0;
    unsigned block_bits = 0;

    explicit Permutation(Swizzle p) {
        if (p.bits > p.shift)
            throw std::invalid_argument("overlapping swizzle masks");
        if (!p.bits || p.base >= 64 || p.shift >= 64 - p.base)
            return;
        block_bits = p.base + p.bits;
        mask = ((Bytes{1} << p.bits) - 1) << p.base;
        shift = p.shift;
    }

    Bytes
    operator()(Bytes address) const noexcept {
        return address ^ ((address >> shift) & mask);
    }

    // A translated warp has the same bank signature if the translation
    // preserves both the input bits of the permutation and bank residues.
    Bytes
    period(Bytes bank_cycle) const {
        if (block_bits + shift >= 64)
            return 0;
        const Bytes block = Bytes{1} << (block_bits + shift);
        const Bytes periods = bank_cycle / std::gcd(block, bank_cycle);
        return periods > maximum / block ? 0 : periods * block;
    }
};

Bytes
iterations(Bytes n, Bytes step, Bytes period) {
    return period ? std::min(n, period / std::gcd(step, period)) : n;
}

bool
dense(const View& view, const auto& axes) {
    Bytes expected = 1;
    for (const std::size_t axis : axes) {
        const Bytes length = (*view.shape)[axis];
        if (length <= 1)
            continue;
        if (static_cast<Bytes>((*view.strides)[axis]) != expected)
            return false;
        // The entire tensor can exceed 64 bits. Once its dense pitch is
        // unrepresentable, any additional varying axis must be strided.
        expected = expected > maximum / length ? maximum : expected * length;
    }
    return true;
}

void
check_operand(const View& view, std::size_t axis) {
    if (!view.shape
        || !view.strides
        || axis >= view.shape->size()
        || view.strides->size() != view.shape->size()
        || view.element.value_or(0) <= 0
        || std::ranges::any_of(*view.shape, [](std::int64_t n) { return n <= 0; }))
        throw std::invalid_argument("expected a positive tensor extent and matching strides");
}

Bytes
magnitude(std::int64_t value) {
    const Bytes bits = static_cast<Bytes>(value);
    return value < 0 ? Bytes{0} - bits : bits;
}

// An element address may be larger than the address space of the modeled
// device. Only its sector residue contributes to a warp's footprint.
Bytes
residue(Bytes a, Bytes b, Bytes sector) {
    if (!b || a <= maximum / b)
        return (a * b) % sector;
    a %= sector;
    b %= sector;
    if (!b || a <= maximum / b)
        return (a * b) % sector;
    Bytes result = 0;
    while (b) {
        if (b & 1)
            result = result >= sector - a ? result - (sector - a) : result + a;
        a = a >= sector - a ? a - (sector - a) : a + a;
        b >>= 1;
    }
    return result;
}
} // namespace

std::string_view
classify(const View& view) {
    if (!view.shape)
        return "unknown";
    const auto& shape = *view.shape;
    if (std::ranges::any_of(shape, [](std::int64_t d) { return d < 0; }))
        return "invalid_shape";
    if (std::ranges::find(shape, 0) != shape.end())
        return "empty";
    const std::size_t rank = shape.size();
    if (!rank)
        return "scalar_contiguous";
    if (!view.strides || view.strides->size() != rank) {
        if (view.channels_last)
            return "channels_last_nhwc";
        return view.contiguous ? "contiguous_rowmajor" : "unknown";
    }
    const auto& strides = *view.strides;
    bool broadcast = false;
    for (std::size_t i = 0; i < rank; ++i) {
        if (shape[i] == 1)
            continue;
        if (strides[i] < 0)
            return "negative_stride_reversed";
        broadcast |= strides[i] == 0;
    }
    if (broadcast)
        return "broadcast_stride0";
    const bool row = dense(view, std::views::iota(std::size_t{0}, rank) | std::views::reverse);
    constexpr std::array<std::size_t, 4> nhwc{1, 3, 2, 0};
    if (rank == 4 && (!row || view.channels_last) && dense(view, nhwc))
        return "channels_last_nhwc";
    if (row)
        return "contiguous_rowmajor";
    if (rank >= 2
        && shape[rank - 2] > 1
        && strides[rank - 2] == 1
        && strides.back() >= shape[rank - 2])
        return "transposed_colmajor";
    return strides.back() == 1 ? "strided_unit_inner" : "strided_noncontiguous";
}

std::optional<Alignment>
alignment(
    const View& view,
    std::size_t axis,
    Bytes max_width,
    std::optional<Bytes> base_alignment
) {
    check_operand(view, axis);
    if (!max_width || base_alignment == 0)
        throw std::invalid_argument("vector width and base alignment must be positive");
    const Bytes element = *view.element;
    const Bytes ideal = std::max(max_width, element);
    const auto& strides = *view.strides;
    if (strides[axis] != 1)
        return Alignment{element, ideal, 0, false};
    if (!view.offset)
        return std::nullopt;
    if (*view.offset < 0)
        throw std::invalid_argument(
            "storage_offset_elems must be >= 0, got " + std::to_string(*view.offset)
        );
    const auto& shape = *view.shape;
    Bytes pitch = *view.offset;
    bool positive = true;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i == axis || shape[i] == 1)
            continue;
        pitch = std::gcd(pitch, magnitude(strides[i]));
        positive &= strides[i] > 0;
    }
    const Bytes inner = shape[axis];
    const Bytes limit = inner > ideal / element ? ideal : inner * element;
    const Bytes base = base_alignment.value_or(0);
    // Power-of-two vector widths and TMA use only the low address bits.
    const Bytes alignment_bytes = std::gcd(base, pitch * element);
    const Bytes width = vector_width(element, limit, alignment_bytes);
    const Bytes period = ideal / std::gcd(ideal, element);
    const bool can_pad = base % ideal == 0 && *view.offset % period == 0;
    const Bytes tail = inner % period;
    return Alignment{
        width,
        ideal,
        can_pad && tail ? period - tail : 0,
        positive && alignment_bytes % 16 == 0 && (inner * element) % 16 == 0
    };
}

Footprint
footprint(const View& view, std::size_t axis, Bytes warp, Bytes sector, bool unit_stride) {
    check_operand(view, axis);
    if (!warp || !sector)
        throw std::invalid_argument("warp and sector sizes must be positive");
    const Bytes lanes = std::min(warp, static_cast<Bytes>((*view.shape)[axis]));
    const Bytes span = *view.element;
    const std::int64_t stride = unit_stride ? 1 : (*view.strides)[axis];
    const Bytes distance = magnitude(stride);
    const std::int64_t offset = view.offset.value_or(0);
    Bytes origin = residue(magnitude(offset), span, sector);
    if (offset < 0 && origin)
        origin = sector - origin;
    // Separate lanes at least one sector apart never touch a common
    // sector. Preserve all lane residues when reducing an enormous pitch.
    Bytes step;
    if (distance <= maximum / span) {
        step = distance * span;
    } else {
        const Bytes extra = residue(distance - 1, span, sector);
        if (sector > maximum - span || extra > maximum - span - sector)
            throw std::overflow_error("sector gap exceeds 64 bits");
        step = span + sector + extra;
    }
    if (stride < 0) {
        const Bytes gap = residue(lanes - 1, step, sector);
        origin = origin >= gap ? origin - gap : sector - (gap - origin);
    }
    const Bytes sectors = sector_count(lanes, origin, step, span, sector);
    const Bytes unique = multiply(stride ? lanes : 1, span);
    const Bytes ideal = 1 + (unique - 1) / sector;
    const double utilization = 100.
                               * static_cast<double>(unique)
                               / (static_cast<double>(sectors) * static_cast<double>(sector));
    return {sectors, ideal, utilization, static_cast<double>(sectors) / static_cast<double>(ideal)};
}

Bytes
vector_width(Bytes element, Bytes limit, Bytes alignment) {
    if (!element || limit < element)
        throw std::invalid_argument("invalid element size or width limit");
    if (!std::has_single_bit(element))
        return element;
    const Bytes width = std::bit_floor(limit);
    return alignment ? std::max(element, std::min(width, alignment & (Bytes{0} - alignment)))
                     : width;
}

Bytes
sector_count(Bytes lanes, Bytes offset, Bytes step, Bytes span, Bytes sector) {
    if (!sector || !span)
        throw std::invalid_argument("sector and access width must be positive");
    if (!lanes)
        return 0;
    offset %= sector;
    if (!step)
        lanes = 1;
    const Bytes quotient = (span - 1) / sector;
    const Bytes remainder = (span - 1) % sector;
    // At most one sector overlaps adjacent disjoint lane intervals. For
    // contiguous vectors their union is one interval (including broadcasts).
    if (step <= span) {
        const Bytes distance = multiply(lanes - 1, step);
        if (distance > maximum - offset || distance + offset > maximum - (span - 1))
            throw std::overflow_error("layout address exceeds 64 bits");
        return 1 + (offset + distance + (span - 1)) / sector;
    }
    const Bytes gap = step - span;
    const Bytes residue = step % sector;
    const Bytes cycle = sector / std::gcd(sector, residue);
    const auto overlaps = [=](Bytes position) { return position > gap; };
    // Count each start sector exactly once, correcting for the missing
    // predecessor at lane zero. The residue sequence repeats after cycle.
    Bytes total = multiply(quotient, lanes);
    for (Bytes lane = 0; lane < std::min(lanes, cycle); ++lane) {
        const Bytes visits = 1 + (lanes - 1 - lane) / cycle;
        const Bytes covered = Bytes{1} + (offset >= sector - remainder) - overlaps(offset);
        Bytes contribution = multiply(visits, covered);
        if (!lane && overlaps(offset)) {
            if (contribution == maximum)
                throw std::overflow_error("sector count exceeds 64 bits");
            ++contribution;
        }
        if (contribution > maximum - total)
            throw std::overflow_error("sector count exceeds 64 bits");
        total += contribution;
        offset = offset >= sector - residue ? offset - (sector - residue) : offset + residue;
    }
    return total;
}

Extent
mapped_extent(Tile t, Swizzle p) {
    const Bytes size = allocation(t);
    const Permutation perm(p);
    const Bytes row = t.stride * t.element;
    const Bytes last = size - row + (t.cols - 1) * t.element;
    if (!perm.mask)
        return {true, last + t.element, 0, 0};
    const Bytes block = Bytes{1} << perm.block_bits;
    if (t.cols == t.stride
        && size % block == 0
        && std::has_single_bit(t.element)
        && t.element <= (Bytes{1} << p.base))
        return {true, size, 0, 0};
    // Earlier complete blocks cannot outrank the block of the final element.
    const Bytes start = last - last % block;
    Bytes high = 0;
    for (Bytes r = start / row; r < t.rows; ++r) {
        const Bytes origin = r * row;
        const Bytes first = origin >= start ? 0 : (start - origin) / t.element;
        for (Bytes c = first; c < t.cols; ++c) {
            const Bytes raw = origin + c * t.element;
            const Bytes mapped = perm(raw);
            if (mapped > maximum - t.element)
                throw std::overflow_error("mapped extent exceeds 64 bits");
            high = std::max(high, mapped + t.element);
            if (high > size)
                return {false, high, raw, mapped};
        }
    }
    return {true, high, 0, 0};
}

Conflicts
bank_conflicts(Tile t, Axis mode, Banks b, Swizzle p) {
    allocation(t);
    if (!b.count || !b.width || !b.warp || !b.phase_lanes || b.phase_lanes > b.warp)
        throw std::invalid_argument("invalid bank or warp geometry");
    const Permutation perm(p);
    const Bytes period = perm.period(multiply(b.count, b.width));
    const Bytes row = t.stride * t.element;
    const Bytes vectors = t.cols / (t.width / t.element);
    const Bytes lanes = mode == Axis::row      ? vectors
                        : mode == Axis::column ? t.rows
                                               : std::min(t.rows, t.cols - t.width / t.element + 1);
    const Bytes delta = mode == Axis::row ? t.width : mode == Axis::column ? row : row + t.element;
    const Bytes outer = mode == Axis::row ? t.rows : mode == Axis::column ? vectors : 1;
    const Bytes stride = mode == Axis::row ? row : t.width;
    const Bytes warps = 1 + (lanes - 1) / b.warp;
    const Bytes windows = warps == 1 ? 1 : iterations(warps, b.warp * delta, period);
    const Bytes passes = iterations(outer, stride, period);
    const bool contiguous = !perm.mask || (Bytes{1} << p.base) >= t.width;
    Conflicts result{1, {}};
    std::vector<Bytes> words;
    // Dense counters are cleared only for touched banks. For very sparse
    // geometries sorting by bank avoids allocating one counter per bank.
    std::vector<Bytes> counts(b.count <= 4096 ? b.count : 0);
    for (Bytes w = 0; w < windows; ++w) {
        const Bytes n = std::min(b.warp, lanes - w * b.warp);
        for (Bytes i = 0; i < passes; ++i) {
            const Bytes origin = i * stride + w * b.warp * delta;
            for (Bytes l = 0; l < n;) {
                const Bytes end = l + std::min(n - l, b.phase_lanes);
                words.clear();
                for (; l < end; ++l) {
                    const Bytes raw = origin + l * delta;
                    if (t.width > t.element && raw % t.width)
                        throw std::invalid_argument(
                            "unaligned "
                            + std::to_string(t.width)
                            + "B vector access at (r="
                            + std::to_string(raw / row)
                            + ", c="
                            + std::to_string((raw % row) / t.element)
                            + ", addr="
                            + std::to_string(raw)
                            + "B)"
                        );
                    if (!w && !i)
                        result.preview.push_back((perm(raw) / b.width) % b.count);
                    const Bytes chunk = contiguous ? t.width : t.element;
                    for (Bytes j = 0; j < t.width; j += chunk) {
                        const Bytes first = perm(raw + j);
                        if (first > maximum - (chunk - 1))
                            throw std::overflow_error("mapped access exceeds 64 bits");
                        const Bytes last = (first + (chunk - 1)) / b.width;
                        for (Bytes word = first / b.width;; ++word) {
                            words.push_back(word);
                            if (word == last)
                                break;
                        }
                    }
                }
                // Same bank and same word is a broadcast, not a conflict.
                if (perm.mask)
                    std::sort(words.begin(), words.end());
                words.erase(std::unique(words.begin(), words.end()), words.end());
                if (counts.empty()) {
                    for (Bytes& word : words)
                        word %= b.count;
                    std::sort(words.begin(), words.end());
                    Bytes run = 0, previous = 0;
                    for (Bytes word : words) {
                        run = word == previous ? run + 1 : 1;
                        result.degree = std::max(result.degree, run);
                        previous = word;
                    }
                } else {
                    for (Bytes& word : words) {
                        word %= b.count;
                        result.degree = std::max(result.degree, ++counts[word]);
                    }
                    for (const Bytes bank : words)
                        counts[bank] = 0;
                }
            }
        }
    }
    return result;
}
} // namespace proofline::layout
