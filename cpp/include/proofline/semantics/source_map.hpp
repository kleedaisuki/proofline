#pragma once

#include "proofline/semantics/source_span.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace proofline::semantics {

struct Position {
    std::size_t line, column;
};

// Stable across processes and hosts for both original and generated source.
[[nodiscard]] std::string source_key(std::string_view bytes);

// Coordinates travel with the semantic program. Replaying a saved image
// must not consult a possibly edited checkout to resolve a location.
struct SourceMap {
    std::string path, module;
    bool package{};
    std::size_t size{};
    std::vector<std::size_t> lines;
    std::string revision{};

    [[nodiscard]] static std::string fingerprint(std::string_view text);
    [[nodiscard]] static SourceMap
    index(std::string path, std::string module, bool package, std::string_view text);
    void validate() const;
    [[nodiscard]] std::size_t offset(Position position) const;
    [[nodiscard]] Position position(std::size_t offset) const;
};

} // namespace proofline::semantics
