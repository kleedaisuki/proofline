#include "proofline/performance/stage_traffic.hpp"

#include <algorithm>
#include <stdexcept>

namespace proofline::performance {
namespace {

// Ordered disjoint coverage, adding only the newly covered bytes. The
// common case (one full weight per stage) allocates at most one range.
class Coverage {
public:
    [[nodiscard]] ByteCount
    bytes() const noexcept {
        return bytes_;
    }

    void
    include(ByteRange range) {
        auto [begin, end] = range;
        if (end <= begin)
            return;
        const auto first = std::lower_bound(
            ranges_.begin(),
            ranges_.end(),
            begin,
            [](ByteRange current, ByteCount value) { return current.second < value; }
        );
        auto last = first;
        while (last != ranges_.end() && last->first <= end) {
            begin = std::min(begin, last->first);
            end = std::max(end, last->second);
            bytes_ -= last->second - last->first;
            ++last;
        }
        bytes_ += end - begin;
        if (first == last) {
            ranges_.insert(first, {begin, end});
        } else {
            *first = {begin, end};
            ranges_.erase(first + 1, last);
        }
    }

    ByteCount
    add(const Coverage& stage) {
        const ByteCount before = bytes_;
        for (const ByteRange& range : stage.ranges_)
            include(range);
        return stage.bytes_ - (bytes_ - before);
    }

private:
    std::vector<ByteRange> ranges_;
    ByteCount bytes_{};
};

struct Access {
    ByteCount bytes{};
    bool parameter{};
    Coverage exact;
    std::unordered_map<std::size_t, ByteCount> signatures;

    void
    read(const OperandRead& source, ByteCount size) {
        parameter = source.parameter;
        const ByteCount amount = std::min(size, source.capacity);
        if (parameter && source.range) {
            exact.include({source.range->first, std::min(source.range->second, source.capacity)});
            bytes = std::max(bytes, exact.bytes());
        } else {
            bytes += std::min(source.capacity - bytes, amount);
            if (parameter && source.view) {
                ByteCount& entry = signatures[*source.view];
                entry = std::max(entry, amount);
            }
        }
    }

    ByteCount
    replay(const Access& stage) {
        if (stage.exact.bytes())
            return exact.add(stage.exact);
        ByteCount overlap = 0;
        for (const auto& [signature, size] : stage.signatures) {
            ByteCount& seen = signatures[signature];
            overlap += std::min(seen, size);
            seen = std::max(seen, size);
        }
        return std::min(overlap, stage.bytes);
    }
};

using AccessMap = std::unordered_map<StorageKey, Access>;

} // namespace

StageTraffic
account_stages(std::span<const StageRead> reads, std::span<const StorageBytes> returned) {
    const std::size_t size = returned.size();
    StageTraffic result;
    result.reads.resize(size);
    result.traffic.resize(size);
    result.cache_hits.resize(size);
    std::vector<AccessMap> touched(size);
    std::vector<StorageBytes> writes(returned.begin(), returned.end());

    for (const StageRead& read : reads) {
        if (read.stage >= size)
            throw std::invalid_argument("stage read outside captured trace");
        ByteCount& total = result.reads[read.stage];
        if (!read.operand) {
            total = std::max(total, read.bytes);
            continue;
        }
        const OperandRead& source = *read.operand;
        if (!read.bytes || source.producer == read.stage)
            continue;
        if (source.producer && *source.producer >= size)
            throw std::invalid_argument("producer outside captured trace");
        Access& root = touched[read.stage][source.storage];
        const ByteCount before = root.bytes;
        root.read(source, read.bytes);
        total += root.bytes - before;
        if (source.producer) {
            ByteCount& escaped = writes[*source.producer][source.storage];
            escaped = std::max(escaped, std::min(source.capacity, read.bytes));
        } else {
            ByteCount& external = result.external_inputs[source.storage];
            external = std::max(external, root.bytes);
        }
    }

    AccessMap history;
    for (std::size_t i = 0; i < size; ++i) {
        ByteCount parameters = 0;
        for (const auto& [storage, stage] : touched[i]) {
            if (!stage.parameter || !stage.bytes)
                continue;
            parameters += stage.bytes;
            const ByteCount overlap = history[storage].replay(stage);
            result.cache_hits[i] += overlap;
            auto [entry, first] = result.reuse.try_emplace(storage, 1);
            if (!first && overlap)
                ++entry->second;
            result.max_reuse = std::max(result.max_reuse, entry->second);
        }
        ByteCount traffic = result.reads[i];
        for (const auto& entry : writes[i])
            traffic += entry.second;
        result.traffic[i] = traffic;
        result.peak_activations = std::max(result.peak_activations, traffic - parameters);
    }
    for (const auto& [storage, observed] : history) {
        if (observed.exact.bytes()) {
            const ByteCount unique = observed.exact.bytes();
            ByteCount& input = result.external_inputs[storage];
            input = std::max(input, unique);
            result.unique_parameters += unique;
        } else if (
            const auto pos = result.external_inputs.find(storage);
            pos != result.external_inputs.end()
        ) {
            result.unique_parameters += pos->second;
        }
    }
    return result;
}
} // namespace proofline::performance
