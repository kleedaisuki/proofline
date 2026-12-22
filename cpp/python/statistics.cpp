#include "proofline/statistics.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <bit>
#include <cstring>
#include <string_view>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_statistics(py::module_& module) {
    module.def(
        "paired_bootstrap",
        [](const std::vector<double>& baseline,
           const std::vector<double>& candidate,
           std::size_t resamples,
           const py::function& randbytes) {
            const auto fill = [&randbytes](std::span<std::uint32_t> words) {
                py::gil_scoped_acquire lock;
                const py::bytes data = randbytes(words.size_bytes()).cast<py::bytes>();
                const std::string_view bytes = data;
                if (bytes.size() != words.size_bytes()) {
                    throw py::value_error("randbytes returned an unexpected number of bytes");
                }
                std::memcpy(words.data(), bytes.data(), bytes.size());
                if constexpr (std::endian::native == std::endian::big) {
                    for (auto& word : words) {
                        word = (word >> 24)
                               | ((word >> 8) & 0x0000ff00u)
                               | ((word << 8) & 0x00ff0000u)
                               | (word << 24);
                    }
                }
            };
            const statistics::Bootstrap samples = [&]() {
                py::gil_scoped_release release;
                return statistics::paired_bootstrap(baseline, candidate, resamples, fill);
            }();
            // The exact policy consumes only distinct middle pairs and their counts.
            py::list pairs;
            for (const auto& [values, count] : samples.median_counts) {
                pairs.append(py::make_tuple(values[0], values[1], values[2], values[3], count));
            }
            py::list overflow;
            for (const auto& [weights, count] : samples.overflow_counts) {
                overflow.append(py::make_tuple(weights, count));
            }
            return py::make_tuple(
                samples.speedups,
                samples.mean_deltas,
                samples.median_deltas,
                pairs,
                overflow
            );
        },
        py::arg("baseline"),
        py::arg("candidate"),
        py::arg("resamples"),
        py::arg("randbytes"),
        "Resample adjacent pairs. The callback provides independent little-endian 32-bit words."
    );
}

} // namespace proofline::bindings
