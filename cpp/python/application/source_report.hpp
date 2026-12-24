#pragma once

#include "proofline/application/source.hpp"

#include <pybind11/pybind11.h>

namespace proofline::bindings::source {

namespace app = application::source;
namespace py = pybind11;

[[nodiscard]] app::Image read_image(const py::dict& document);
[[nodiscard]] py::dict
report(const app::Study& result, const std::string& stage, const app::Request& request);
[[nodiscard]] std::string
render(const app::Study& result, const app::Request& request, bool diagnostics);

} // namespace proofline::bindings::source
