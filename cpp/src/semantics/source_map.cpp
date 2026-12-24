#include "proofline/semantics/source_map.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>

namespace proofline::semantics {

std::string
source_key(std::string_view text) {
    std::uint64_t key = 14695981039346656037ULL;
    for (const unsigned char byte : text)
        key = (key ^ byte) * 1099511628211ULL;
    return std::to_string(key);
}

std::string
SourceMap::fingerprint(std::string_view text) {
    // Include helpers and imports outside extracted classes, even for
    // same-size edits. v1 images predating revision tags have an empty tag.
    return "fnv1a64:" + source_key(text);
}

SourceMap
SourceMap::index(std::string path, std::string module, bool package, std::string_view text) {
    SourceMap map{std::move(path), std::move(module), package, text.size(), {0}, fingerprint(text)};
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n')
            ++i;
        if (text[i] == '\n' || text[i] == '\r')
            map.lines.push_back(i + 1);
    }
    return map;
}

void
SourceMap::validate() const {
    if (lines.empty()
        || lines.front() != 0
        || lines.back() > size
        || std::adjacent_find(lines.begin(), lines.end(), std::greater_equal<>()) != lines.end())
        throw std::invalid_argument(path + ": invalid source line table");
}

std::size_t
SourceMap::offset(Position position) const {
    const auto [line, column] = position;
    if (line == 0
        || line > lines.size()
        || column > size - lines[line - 1]
        || (line < lines.size() && column >= lines[line] - lines[line - 1]))
        throw std::invalid_argument(
            path
            + ": position outside source snapshot at "
            + std::to_string(line)
            + ":"
            + std::to_string(column)
        );
    return lines[line - 1] + column;
}

Position
SourceMap::position(std::size_t offset) const {
    if (offset > size)
        throw std::invalid_argument(path + ": offset outside source snapshot");
    const auto row = std::upper_bound(lines.begin(), lines.end(), offset);
    return {static_cast<std::size_t>(row - lines.begin()), offset - row[-1]};
}

} // namespace proofline::semantics
