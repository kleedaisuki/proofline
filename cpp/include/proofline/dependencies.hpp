#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace proofline::dependencies {

using Registers = std::vector<std::string>;

// Use and def vectors preserve multiplicity: add(x,x) has two dependency edges.
// For a candidate accumulator update, independent_inputs holds all inputs that
// must be independent of the accumulator. An empty set and no candidate differ.
struct Instruction {
    Registers outputs;
    Registers inputs;
    bool conditional;
    bool load;
    bool arithmetic;
    std::optional<Registers> independent_inputs;
};

struct Chain {
    std::size_t length{};
    std::optional<std::string> last_register;
};

struct BlockSummary {
    std::size_t depth{};
    Chain arithmetic;
    Chain reduction;
    std::vector<std::size_t> near_loads;
    std::size_t near_edges{};
    std::optional<std::size_t> closest_use;
};

[[nodiscard]] BlockSummary
analyze(std::span<const Instruction> instructions, std::size_t near_distance);

} // namespace proofline::dependencies
