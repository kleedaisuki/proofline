#pragma once

#include "deployment_extent.hpp"
#include "proofline/transformation/deployment.hpp"

#include <functional>

namespace proofline::transformation::deploy::weights_detail {

using Actuals = std::map<Id, semantics::ValueType>;

struct Matrix {
    std::size_t rows, cols;
};

struct Estimate {
    machine::Cost baseline, cached;
};

[[nodiscard]] std::optional<Matrix> matrix(const semantics::Term&, const Actuals&);
[[nodiscard]] std::optional<Estimate> per_invocation(
    const Context&,
    const std::string& symbol,
    Alternative&,
    const std::function<std::optional<Estimate>(const Actuals&)>&
);

// Each matcher emits whole alternatives against original source coordinates.
// The common pass installs the same weight-lifetime helpers for every family.
void fold(const Context&, Families&);
void merge(const Context&, Families&);
void pack(const Context&, Families&);

// A joint producer/consumer can read columns directly from the packed
// matrix. The caller owns the cut and checks the owner and all producers
// before evaluating this unconditional tensor expression in column order.
[[nodiscard]] std::optional<std::string> packed_result(
    const Context&,
    const semantics::Function&,
    std::span<const semantics::Term* const> calls,
    std::vector<Helper>& helpers,
    Family* projection_cost = nullptr,
    const semantics::Term* shared_input = nullptr,
    double* output_bytes = nullptr
);

// A joint caller has one entry for the entire region, including its
// producers. Only standalone weight transformations own a local entry.
enum class Entry { Local, Joint };
void instantiate(const Context&, Alternative&, Entry);

} // namespace proofline::transformation::deploy::weights_detail
