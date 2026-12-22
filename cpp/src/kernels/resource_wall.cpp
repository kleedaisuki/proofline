#include "proofline/kernels/resource_wall.hpp"
#include <bit>
#include <unordered_map>

namespace proofline::kernels::resource_detail {
std::vector<std::pair<std::size_t, std::size_t>>
partners(const std::vector<fusion::Group>& groups) {
    using Word = std::uint64_t;
    constexpr std::size_t width = 64;
    std::vector<std::unordered_map<fusion::Id, Word>> masks((groups.size() + width - 1) / width);
    for (std::size_t i = 0; i < groups.size(); ++i)
        for (const auto id : groups[i])
            masks[i / width][id] |= Word{1} << (i % width);

    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    std::size_t end = groups.size();
    for (std::size_t i = 0; i + 1 < end; ++i) {
        for (std::size_t j = i + 1; j < end; j = (j / width + 1) * width) {
            const auto& block = masks[j / width];
            Word bits = ~Word{0} << (j % width);
            for (const auto id : groups[i]) {
                const auto found = block.find(id);
                if (found != block.end())
                    bits &= ~found->second;
                if (!bits)
                    break;
            }
            if (!bits)
                continue;
            const std::size_t k = j / width * width + std::countr_zero(bits);
            if (k < end) {
                pairs.emplace_back(i, k);
                // Later first partners can improve only with an earlier second.
                end = k;
            }
            break;
        }
    }
    return pairs;
}
} // namespace proofline::kernels::resource_detail
