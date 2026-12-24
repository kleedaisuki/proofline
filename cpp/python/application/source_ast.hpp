#pragma once

#include "proofline/semantics/python/syntax.hpp"
#include "proofline/semantics/source_map.hpp"

#include <pybind11/pybind11.h>

namespace proofline::bindings::source {

[[nodiscard]] semantics::python::SyntaxTree import_tree(
    pybind11::handle tree,
    const semantics::SourceMap& file,
    std::size_t id,
    std::string_view text,
    semantics::python::Detail detail = semantics::python::Detail::Bodies
);

} // namespace proofline::bindings::source
