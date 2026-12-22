#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace proofline::semantics {

struct Writer {
    std::int64_t node;
    std::optional<std::int64_t> stage{};
};

// Live trace session. Tensor views refer to the same storage key. Reads
// observe the preceding write, while writes must also follow every reader
// of the previous version. Nodes arrive exactly once in execution order.
class TraceAccess {
public:
    using Key = std::int64_t;

    void register_external(std::span<const Key> roots);
    [[nodiscard]] std::optional<Writer> latest(Key root) const;
    [[nodiscard]] std::vector<Key>
    record(Writer writer, std::span<const Key> reads, std::span<const Key> writes);
    [[nodiscard]] std::vector<Key> external_mutations() const;

private:
    struct Storage {
        std::optional<Writer> writer;
        std::vector<Key> readers;
        bool external{};
    };

    std::unordered_map<Key, Storage> roots_;
};

} // namespace proofline::semantics
