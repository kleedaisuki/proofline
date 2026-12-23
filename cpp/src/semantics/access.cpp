#include "proofline/semantics/access.hpp"

#include <algorithm>

namespace proofline::semantics {
namespace {
void
canonicalize(std::vector<TraceAccess::Key>& ids) {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
}
} // namespace

void
TraceAccess::register_external(std::span<const Key> roots) {
    for (const Key root : roots)
        roots_[root].external = true;
}

std::optional<Writer>
TraceAccess::latest(Key root) const {
    const auto it = roots_.find(root);
    return it == roots_.end() ? std::nullopt : it->second.writer;
}

std::vector<TraceAccess::Key>
TraceAccess::record(Writer writer, std::span<const Key> reads, std::span<const Key> writes) {
    std::vector<Key> parents;
    parents.reserve(reads.size());
    for (const Key root : reads) {
        Storage& storage = roots_[root];
        if (!storage.readers.empty() && storage.readers.back() == writer.node)
            continue;
        if (storage.writer)
            parents.push_back(storage.writer->node);
        storage.readers.push_back(writer.node);
    }
    for (const Key root : writes) {
        Storage& storage = roots_[root];
        if (storage.writer && storage.writer->node == writer.node)
            continue;
        // A read-modify-write observes its own input, not its own result.
        if (!storage.readers.empty() && storage.readers.back() == writer.node)
            storage.readers.pop_back();
        else if (storage.writer)
            parents.push_back(storage.writer->node);
        parents.insert(parents.end(), storage.readers.begin(), storage.readers.end());
        storage.readers.clear();
        storage.writer = writer;
    }
    canonicalize(parents);
    return parents;
}

std::vector<TraceAccess::Key>
TraceAccess::external_mutations() const {
    std::vector<Key> result;
    for (const auto& [key, storage] : roots_)
        if (storage.external && storage.writer)
            result.push_back(storage.writer->node);
    canonicalize(result);
    return result;
}
} // namespace proofline::semantics
