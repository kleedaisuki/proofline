#pragma once

#include <proofline/evidence/ptx_integer.hpp>
#include <proofline/evidence/ptx_program.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>

namespace proofline::ptx::registers {

using Site = std::size_t;
using Source = std::pair<std::string, std::optional<Site>>;
using Constant = std::optional<Integer>;

enum class Scope { Cta, Warp, WarpLane, Lane, Divergent };

enum Class : unsigned {
    Zero = 1,
    Subnormal = 2,
    Normal = 4,
    NegativeInfinity = 8,
    PositiveInfinity = 16,
    NaN = 32,
    Finite = Zero | Subnormal | Normal,
    Unknown = Finite | NegativeInfinity | PositiveInfinity,
};
enum class Predicate {
    Unknown,
    Constant,
    Cta,
    Warp,
    Thread,
    Leader,
    ConditionalLeader,
    Elect,
    Subset,
    SubsetGe,
    Finite,
    NegativeInfinity,
    Ready
};

struct Test {
    Predicate kind = Predicate::Unknown;
    bool positive = false;
    unsigned axes{};
    Integer argument{};
    Source operand{};
    bool operator==(const Test&) const = default;
};

struct Pointer {
    std::string symbol;
    Constant offset;
    bool lane_private{};
    Constant stride;
    auto operator<=>(const Pointer&) const = default;
};

struct Product {
    Site multiply;
    Constant index;
    Constant stride;
    Integer addend{};
    bool symbolic{};
    std::size_t shift{};
    std::optional<Site> conversion;
    bool operator==(const Product&) const = default;
};

struct Identity {
    enum class Kind { Integer, Floating, Symbol, Special, Uniform } kind;
    std::string token;
    Site site{};
    bool operator==(const Identity&) const = default;
};

// An affine map over bits rather than integers. Column i is the output XOR
// delta when bit i of tid.x flips. Ten columns cover a 1024-thread CTA.
// Base denotes a shared symbol; Address adds the symbolic base *after* the
// bit permutation. Bitwise operations on an unknown base are not affine.
struct LaneBits {
    enum class Kind { Linear, Swizzled, Predicate, Base, Address } kind{};
    std::array<std::uint32_t, 10> columns{};
    std::uint32_t bias{};
    bool operator==(const LaneBits&) const = default;
};

// The numerical value, where available, is separate from the reaching
// definition and the lane/alias facts. A join can preserve one without another.
struct Value {
    std::optional<Site> definition;
    Scope scope{Scope::Cta};
    Constant integer;
    std::optional<bool> boolean;
    std::optional<double> floating;
    std::optional<std::uint32_t> raw_word;
    bool bit_move{};
    unsigned classes{Unknown};
    bool from_max{};
    bool infinity_difference{};
    std::set<Source> origins;
    std::set<Pointer> pointers;
    Test predicate{};
    std::optional<Identity> identity;
    unsigned axes{};
    bool warp_id{};
    Constant offset;
    Constant stride;
    bool dependent_y{};
    std::optional<Product> multiply;
    std::optional<Product> extended;
    bool ftz_exp{};
    std::optional<LaneBits> lane_bits;
    bool operator==(const Value&) const = default;
};

enum class Operation {
    Kill,
    Parameter,
    Move,
    Address,
    Election,
    Vote,
    Test,
    Compare,
    Wait,
    Select,
    Bit,
    Multiply,
    Add,
    Arithmetic,
    Convert,
    Maximum,
    Subtract,
    Float
};

struct Instruction {
    Operation operation{};
    std::string opcode;
    std::vector<std::string> destinations;
    std::vector<std::string> sources;
    std::vector<std::string> reads;
    bool predicated{};
    std::optional<Pointer> loaded_pointer;
};

struct Constants {
    std::unordered_map<std::string, Integer> integers;
    // The string is a canonical, locale-independent identity for the literal.
    std::unordered_map<std::string, std::pair<double, std::string>> floats;
    std::set<std::string> shared;
    double minimum_normal;
    std::optional<Integer> max_threads;
    bool one_dimensional;
};

using Fact = std::shared_ptr<const Value>;
using Environment = std::unordered_map<std::string, Fact>;

struct Reaching {
    bool converged{};
    // Publish only reads requested by other analyses. Capturing the full
    // register namespace at every instruction is quadratic in SSA-like PTX.
    std::vector<Environment> inputs;
    // Loop preheaders need constants after the final instruction of a block.
    std::vector<std::unordered_map<std::string, Integer>> outgoing_constants;
};

[[nodiscard]] Reaching analyze(
    const SiteProgram& program,
    std::span<const Instruction> instructions,
    const Constants& constants,
    std::size_t budget
);
} // namespace proofline::ptx::registers
