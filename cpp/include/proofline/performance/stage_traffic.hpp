#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace proofline::performance {

using StorageKey = std::int64_t;
using ByteCount = std::uint64_t;
using ByteRange = std::pair<ByteCount, ByteCount>;
using StorageBytes = std::unordered_map<StorageKey, ByteCount>;

struct OperandRead {
    StorageKey storage;
    ByteCount capacity;
    std::optional<std::size_t> producer;
    bool parameter;
    // Ranges are half-open offsets into a known contiguous storage. For
    // strided views an opaque identity establishes equality, not overlap.
    std::optional<ByteRange> range;
    std::optional<std::size_t> view;
};

struct StageRead {
    std::size_t stage;
    ByteCount bytes;
    // A custom op can declare a lower bound on the bytes read so far. The
    // bound applies here, before any subsequent epilogue reads on this stage.
    std::optional<OperandRead> operand;
};

struct StageTraffic {
    std::vector<ByteCount> reads;
    std::vector<ByteCount> traffic;
    std::vector<ByteCount> cache_hits;
    StorageBytes external_inputs;
    std::unordered_map<StorageKey, std::size_t> reuse;
    ByteCount unique_parameters{};
    ByteCount peak_activations{};
    std::size_t max_reuse{};
};

// Use execution order for read events, stage order for cache reuse. The
// outer result-escape span contains one (possibly empty) map per stage.
// Compulsory model I/O additionally includes outputs returned to the caller.
[[nodiscard]] StageTraffic
account_stages(std::span<const StageRead> reads, std::span<const StorageBytes> returned);
} // namespace proofline::performance
