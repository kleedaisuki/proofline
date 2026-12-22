#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace proofline::semantics {

using Id = std::int64_t;

enum class Effect { Pure, Write, Random, State, Host, Opaque };
enum class DependencyScope { Execution, Dataflow };

// Each instruction produces one value, possibly a tuple. A projection is
// a distinct instruction. IDs are local to the capture, never pointers.
struct Instruction {
    Id id;
    std::string name;
    std::vector<Id> inputs;
    Effect effect{Effect::Pure};
    // alias names a preceding value. storage groups external references
    // to the same buffer; this opaque key is discarded after indexing.
    std::optional<Id> alias;
    std::optional<Id> storage;
    std::string origin;
    std::optional<std::vector<std::int64_t>> shape;
    std::string dtype;
    // Additional destinations for a multi-buffer mutation. No tuple
    // result should be treated as an alias of its first element.
    std::vector<Id> writes;
};

struct Operation {
    Id id;
    std::string name;
    std::vector<Id> inputs;  // Operand occurrences, including repeats.
    std::vector<Id> parents; // Distinct direct predecessors in first-use order.
    std::vector<Id> users;
    std::size_t uses{};
    bool observable{};
    bool barrier{};
    Effect effect;
    Id storage; // ID of the first value in this alias set.
    std::size_t version;
    std::string origin;
    std::optional<std::vector<std::int64_t>> shape;
    std::string dtype;
    // Version at read time can differ from the defining op after a write
    // through an alias. Values and versions are aligned with input occurrences.
    std::vector<std::size_t> input_versions;
};

// An immutable, host-independent snapshot. Operation order is the supplied
// topological order, independent of how each adapter numbers its values.
class Region {
public:
    Region(
        std::vector<Instruction> instructions,
        std::vector<Id> outputs,
        std::vector<std::string> assumptions = {}
    );

    [[nodiscard]] std::span<const Operation>
    operations() const noexcept {
        return operations_;
    }

    [[nodiscard]] const Operation& at(Id id) const;

    [[nodiscard]] std::span<const Id>
    outputs() const noexcept {
        return outputs_;
    }

    [[nodiscard]] std::span<const std::string>
    assumptions() const noexcept {
        return assumptions_;
    }

    // Preserve visible effects even when their return value is unused.
    [[nodiscard]] std::vector<Id> live() const;

    // Ordering constraints for a scheduled subset in original program order.
    // Effect fences are control edges, not extra operand uses. A cost-only
    // dataflow projection may ignore them; executable schedules keep them.
    [[nodiscard]] std::vector<std::vector<Id>> dependencies(
        std::span<const Id> active,
        DependencyScope scope = DependencyScope::Execution
    ) const;

private:
    std::vector<Operation> operations_;
    std::unordered_map<Id, std::size_t> index_;
    std::vector<Id> outputs_;
    std::vector<std::string> assumptions_;
};

// Inputs to the OpNode adapter can be a whole cost DAG or a slice after
// hoisting. A missing exit declaration means the graph's sinks; an explicit
// empty list describes a calculation whose only observable work is effects.
struct Capture {
    std::vector<Instruction> instructions;
    std::optional<std::vector<Id>> outputs;
    std::vector<Id> mutations;
    std::vector<std::string> assumptions;
    bool slice{};
};

[[nodiscard]] Region prepare_region(Capture capture);

} // namespace proofline::semantics
