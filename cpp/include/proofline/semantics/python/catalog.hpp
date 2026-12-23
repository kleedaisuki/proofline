#pragma once

#include <string>
#include <string_view>

namespace proofline::semantics::python {

// These names are fully resolved imports, never the spelling at the use site.
// Preserve unknown identifiers, including a project's own Module and Linear.
[[nodiscard]] bool is_module_type(std::string_view qualified);
[[nodiscard]] std::string canonical_symbol(std::string_view qualified);

} // namespace proofline::semantics::python
