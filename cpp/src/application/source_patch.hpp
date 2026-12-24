#pragma once

#include "proofline/application/source_publication.hpp"

#include <iosfwd>
#include <string_view>

namespace proofline::application::source {

// The two snapshots are already encoded in the source file's original
// encoding. Stream one Git patch section without normalizing its bytes.
void write_patch(std::ostream& out, const FileChange& change, std::string_view canonical_path);

} // namespace proofline::application::source
