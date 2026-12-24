#include "link_workload.hpp"
#include "proofline/semantics/dimension.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <stdexcept>

namespace proofline::semantics::workload {
namespace {

using Table = std::map<Id, TensorFacts>;

const Term&
definition(const Function& fn, Id id) {
    // Python and spec importers assign dense IDs. Reopened programs also
    // permit a producer's original non-dense SSA identity.
    if (static_cast<std::size_t>(id) < fn.terms.size() && fn.terms[id].id == id)
        return fn.terms[id];
    const auto it = std::ranges::find(fn.terms, id, &Term::id);
    if (it == fn.terms.end())
        throw std::invalid_argument("Unknown selection operand in " + fn.symbol);
    return *it;
}

std::optional<std::int64_t>
integer(std::string_view text) {
    if (text.empty())
        return {};
    std::int64_t value{};
    const auto end = text.data() + text.size();
    const auto [pos, error] = std::from_chars(text.data(), end, value);
    if (error == std::errc{} && pos == end)
        return value;
    return {};
}

std::optional<std::size_t>
axis(const std::string& value, std::size_t rank) {
    auto index = integer(value);
    if (!index)
        return {};
    if (*index < 0)
        *index += static_cast<std::int64_t>(rank);
    if (*index < 0 || static_cast<std::size_t>(*index) >= rank)
        return {};
    return static_cast<std::size_t>(*index);
}

struct Bounds {
    std::int64_t start, stop, step;
};

std::optional<std::int64_t>
component(const Term& selector, const Table& facts, std::string_view name, std::int64_t fallback) {
    const auto attr = selector.attributes.find(name);
    if (attr == selector.attributes.end())
        return fallback;
    const auto pos = axis(attr->second, selector.inputs.size());
    return pos ? integer(facts.at(selector.inputs[*pos]).scalar.value_or("")) : std::nullopt;
}

std::optional<Bounds>
slice(const Term& selector, const Table& facts, std::int64_t size) {
    const auto lower = component(selector, facts, "lower", 0);
    const auto upper = component(selector, facts, "upper", size);
    const auto step = component(selector, facts, "step", 1);
    if (!lower || !upper || !step || *step <= 0 || size < 0)
        return {};
    const auto bound = [&](std::int64_t x) {
        return std::clamp(x < 0 ? x + size : x, std::int64_t{}, size);
    };
    return Bounds{bound(*lower), bound(*upper), *step};
}

std::optional<std::string>
slice_extent(const Term& selector, const Table& facts, const std::string& extent) {
    if (selector.inputs.empty())
        return extent;
    if (const auto size = integer(extent)) {
        const auto range = slice(selector, facts, *size);
        if (!range)
            return {};
        const auto count =
            range->stop <= range->start ? 0 : 1 + (range->stop - range->start - 1) / range->step;
        return std::to_string(count);
    }
    const auto lower = component(selector, facts, "lower", 0);
    const auto upper = component(selector, facts, "upper", 0);
    const auto step = component(selector, facts, "step", 1);
    if (!lower || !upper || !step || *step <= 0)
        return {};
    // Python clips bounds even when the sequence is shorter than a
    // requested decode window. Express that clipping on the symbolic axis.
    const auto clipped = [&](std::int64_t k) {
        return k < 0 ? "max(0, (" + extent + ")" + std::to_string(k) + ")"
                     : "min(" + extent + ", " + std::to_string(k) + ")";
    };
    const bool tail = !selector.attributes.contains("upper");
    std::string count;
    if (*lower == 0)
        count = tail ? extent : clipped(*upper);
    else if (tail && *lower < 0)
        count = "min(" + extent + ", " + std::to_string(*lower).substr(1) + ")";
    else {
        const std::string end = tail ? extent : clipped(*upper);
        count = "max(0, (" + end + ")-" + clipped(*lower) + ")";
    }
    return *step == 1 ? count : "ceildiv(" + count + ", " + std::to_string(*step) + ")";
}

std::optional<Shape>
selected_shape(
    const Function& fn,
    const Table& facts,
    const Shape& source,
    const Term& index,
    const std::optional<refinement::Strides>& strides,
    std::optional<refinement::Strides>& steps
) {
    std::span<const Id> selectors =
        index.op == "tuple" ? std::span<const Id>(index.inputs) : std::span<const Id>(&index.id, 1);
    const auto kind = [](const Term& term) {
        return term.op == "constant" && term.attributes.contains("kind")
                   ? std::string_view(term.attributes.at("kind"))
                   : std::string_view{};
    };
    std::size_t consumed = 0;
    for (const Id id : selectors) {
        const auto item = kind(definition(fn, id));
        if (item != "NoneType" && item != "ellipsis")
            ++consumed;
    }
    if (consumed > source.size())
        return {};
    Shape result;
    if (strides && strides->size() == source.size())
        steps.emplace();
    const auto append = [&](std::size_t start, std::size_t stop) {
        result.insert(result.end(), source.begin() + start, source.begin() + stop);
        if (steps)
            steps->insert(steps->end(), strides->begin() + start, strides->begin() + stop);
    };
    std::size_t current = 0;
    bool ellipsis = false, gathered = false;
    for (const Id id : selectors) {
        const Term& item = definition(fn, id);
        if (kind(item) == "NoneType") {
            result.push_back("1");
            if (steps) {
                if (current == source.size())
                    steps->push_back(1);
                else if (
                    const auto stride = refinement::stride_product(
                        (*strides)[current],
                        integer(source[current]).value_or(-1)
                    )
                )
                    steps->push_back(*stride);
                else
                    steps.reset();
            }
            continue;
        }
        if (kind(item) == "ellipsis") {
            if (ellipsis)
                return {};
            ellipsis = true;
            const auto next = current + source.size() - consumed;
            append(current, next);
            current = next;
            continue;
        }
        const auto& extent = source[current++];
        if (item.op == "slice") {
            auto length = slice_extent(item, facts, extent);
            if (!length)
                return {};
            result.push_back(std::move(*length));
            if (steps) {
                const auto step = component(item, facts, "step", 1);
                const auto stride =
                    refinement::stride_product((*strides)[current - 1], step.value_or(-1));
                if (stride)
                    steps->push_back(*stride);
                else
                    steps.reset();
            }
        } else if (
            item.op == "list"
            && !gathered
            && facts.at(id).dimensions
            && std::ranges::all_of(*facts.at(id).dimensions, [](const auto& x) {
                   return integer(x).has_value();
               })
        ) {
            // A single integer gather preserves its axis, unlike x[:, -1].
            gathered = true;
            steps.reset(); // Advanced indexing allocates independent storage.
            result.push_back(std::to_string(item.inputs.size()));
        } else if (!integer(facts.at(id).scalar.value_or("")))
            return {};
    }
    append(current, source.size());
    return result;
}

// Local tuples borrow existing definitions. Across a call boundary the
// elements have already been specialized by the edge's axis bindings.
class Elements {
    const Term& producer_;
    const Table& facts_;
    std::span<const TensorFacts> returned_;

public:
    Elements(const Term& producer, const Table& facts, const Aggregates& returned)
        : producer_(producer),
          facts_(facts) {
        if (const auto it = returned.find(producer.id); it != returned.end())
            returned_ = it->second;
    }

    std::size_t
    size() const {
        return producer_.op == "tuple" || producer_.op == "list" ? producer_.inputs.size()
                                                                 : returned_.size();
    }

    const TensorFacts&
    operator[](std::size_t index) const {
        return returned_.empty() ? facts_.at(producer_.inputs[index]) : returned_[index];
    }
};

void
combine(const Term& term, const Elements& group, const Table& facts, TensorFacts& result) {
    if (!group.size())
        return;
    const auto& first = group[0].type;
    if (!first.shape)
        return;
    const bool stack = term.op == "stack";
    Shape shape = *first.shape;
    const auto dim = axis(
        term.inputs.size() > 1 ? facts.at(term.inputs[1]).scalar.value_or("") : "0",
        shape.size() + stack
    );
    if (!dim)
        return;
    for (std::size_t i = 1; i < group.size(); ++i) {
        const auto& other = group[i].type.shape;
        if (!other || other->size() != shape.size())
            return;
        for (std::size_t j = 0; j < shape.size(); ++j) {
            if (!stack && j == *dim)
                shape[j] = simplify_dimension(shape[j] + "+" + (*other)[j]);
            else if (shape[j] != (*other)[j])
                return;
        }
    }
    if (stack)
        shape.insert(shape.begin() + *dim, std::to_string(group.size()));
    result.type = {std::move(shape), first.dtype, first.device, "contiguous"};
}

} // namespace

void
join_value(TensorFacts& common, const TensorFacts& incoming) {
    if (common.type != incoming.type)
        common.type = {};
    if (common.dimensions != incoming.dimensions)
        common.dimensions.reset();
    if (common.scalar != incoming.scalar)
        common.scalar.reset();
}

std::vector<TensorFacts>
returned_elements(
    const Function& function,
    std::span<const Id> outputs,
    const FunctionFacts& summary,
    const Aggregates& returned
) {
    std::vector<TensorFacts> elements;
    for (const Id output : outputs) {
        const Elements values(definition(function, output), summary.facts, returned);
        if (!values.size())
            return {};
        if (elements.empty()) {
            elements.reserve(values.size());
            for (std::size_t i = 0; i < values.size(); ++i)
                elements.push_back({values[i].type, values[i].dimensions, values[i].scalar});
        } else {
            if (elements.size() != values.size())
                return {};
            // A disagreement in one return position does not invalidate
            // the independent tensor in a different position.
            for (std::size_t i = 0; i < values.size(); ++i)
                join_value(elements[i], values[i]);
        }
    }
    return elements;
}

std::optional<refinement::Strides>
project_selection(
    const Function& function,
    const Table& facts,
    const Aggregates& returned,
    const Term& term,
    std::span<const TensorFacts> operands,
    const std::optional<refinement::Strides>& source_strides,
    TensorFacts& result
) {
    if (term.inputs.empty() || term.type.shape)
        return {};
    const auto& producer = definition(function, term.inputs.front());
    const Elements group(producer, facts, returned);
    if (term.op == "stack" || term.op == "cat") {
        combine(term, group, facts, result);
        return {};
    }
    if (term.inputs.size() < 2)
        return {};
    const auto& selector = definition(function, term.inputs[1]);
    // The branch may have established extents or invalidated the original
    // definition before this selection.
    const auto& value = operands.front();
    const auto& index = operands[1];
    if (group.size() && index.scalar) {
        // A projection borrows the producer's type, never its computation
        // cost. Otherwise tuple unpacking would charge every matmul twice.
        if (const auto i = axis(*index.scalar, group.size())) {
            const auto& entry = group[*i];
            result.type = entry.type;
            result.scalar = entry.scalar;
            result.dimensions = entry.dimensions;
        }
    } else if (producer.op == "unbind" && index.scalar && !producer.inputs.empty()) {
        const auto& type = facts.at(producer.inputs.front()).type;
        if (!type.shape)
            return {};
        const auto dim = axis(
            producer.inputs.size() == 1 ? "0" : facts.at(producer.inputs[1]).scalar.value_or(""),
            type.shape->size()
        );
        if (dim) {
            result.type = type;
            result.type.shape->erase(result.type.shape->begin() + *dim);
            result.type.layout = "strided";
        }
    } else if (value.dimensions && selector.op == "slice") {
        const auto range =
            slice(selector, facts, static_cast<std::int64_t>(value.dimensions->size()));
        if (!range)
            return {};
        result.dimensions.emplace();
        for (auto k = range->start; k < range->stop;) {
            result.dimensions->push_back(value.dimensions->at(k));
            if (range->step >= range->stop - k)
                break;
            k += range->step;
        }
    } else if (value.type.shape) {
        std::optional<refinement::Strides> steps;
        if (auto shape = selected_shape(
                function,
                facts,
                *value.type.shape,
                selector,
                source_strides,
                steps
            )) {
            result.type = {std::move(shape), value.type.dtype, value.type.device, "strided"};
            return steps;
        }
    }
    return {};
}

} // namespace proofline::semantics::workload
