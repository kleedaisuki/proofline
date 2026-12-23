#pragma once

#include "proofline/semantics/source_span.hpp"

#include <pybind11/pybind11.h>

#include <functional>

namespace proofline::bindings::source {
namespace py = pybind11;
using Locations = std::function<py::object(semantics::SourceSpan)>;
} // namespace proofline::bindings::source
