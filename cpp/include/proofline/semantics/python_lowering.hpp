#pragma once

#include "proofline/semantics/python_index.hpp"
#include "proofline/semantics/semantic_program.hpp"

namespace proofline::semantics::python {

// Keep definitions and uses separate. A model method is lowered once, even
// if many receivers bind it and every call site has different tensor facts.
// The result owns its values; locations address the original file snapshots.
enum class Exports { Models, Library };
[[nodiscard]] Program
lower(std::span<const SourceFile> files, const Index& index, Exports exports = Exports::Models);

} // namespace proofline::semantics::python
