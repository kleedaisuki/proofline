#include "proofline/resources/architecture.hpp"

#include <limits>
#include <stdexcept>
#include <string_view>

namespace proofline::resources {
namespace {

struct Entry {
    ArchitectureTemplate spec;
    ArchitectureFeatures features;
};

const Entry*
template_for(std::string_view name) {
#include "architectures.inc"
    return nullptr;
}

std::string
normalize(std::string text) {
    constexpr std::string_view whitespace = " \t\n\r";
    const auto start = text.find_first_not_of(whitespace);
    if (start == std::string::npos)
        return {};
    text = text.substr(start, text.find_last_not_of(whitespace) - start + 1);
    for (char& c : text)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    return text;
}

} // namespace

BuiltinArchitecture
builtin_architecture(const ResourceProfile& profile) {
    const Device& d = profile.device();
    if (!(d.array_width >= 0
          && d.array_width < static_cast<double>(std::numeric_limits<occupancy::Count>::max())))
        throw std::invalid_argument("Invalid matrix array width");
    const DeviceArchitecture device{
        normalize(d.architecture),
        normalize(d.vendor),
        d.cluster_size > 1.,
        d.shared_bytes == 0. ? std::nullopt : std::optional<double>(d.shared_bytes / 1024.),
        d.tensor_memory_bytes > 0.,
        static_cast<occupancy::Count>(d.array_width)
    };
    const Entry* row = template_for(device.arch);
    const ArchitectureMatch match = match_architecture(device, row != nullptr);
    if (match.key != device.arch)
        row = template_for(match.key);
    if (!row)
        throw std::invalid_argument("Unknown architecture template: " + match.key);
    return {match.resolve(device, row->spec), row->features};
}
} // namespace proofline::resources
