#include "proofline/dependencies.hpp"

#include <algorithm>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace proofline::dependencies {
namespace {

using Name = std::string_view;
using Ancestry = std::unordered_set<Name>;

struct Definition {
    std::size_t depth{};
    std::size_t arithmetic{};
    std::size_t reduction{};
    Ancestry ancestors;
    std::vector<std::size_t> loads;
};

void
extend(Chain& best, std::size_t length, Name reg) {
    if (length > best.length) {
        best.length = length;
        best.last_register = reg;
    }
}

} // namespace

BlockSummary
analyze(std::span<const Instruction> instructions, std::size_t near_distance) {
    // Only potential accumulator names can be queried for ancestry. Projecting
    // to this set avoids a quadratic transitive closure on long SSA chains.
    Ancestry watched;
    for (const Instruction& ins : instructions) {
        if (ins.independent_inputs && ins.outputs.size() == 1) {
            watched.insert(ins.outputs.front());
        }
    }

    BlockSummary result;
    std::unordered_map<Name, Definition> registers;
    std::vector<bool> consumed(instructions.size());
    Ancestry ancestors;
    for (std::size_t index = 0; index < instructions.size(); ++index) {
        const Instruction& ins = instructions[index];
        if (ins.inputs.empty() && ins.outputs.empty()) {
            continue;
        }
        // All dependencies refer to the definitions *before* this write,
        // including read-modify-write instructions and vector destinations.
        ancestors.clear();
        std::size_t depth = 1;
        std::size_t arithmetic = 1;
        for (const Name source : ins.inputs) {
            if (watched.contains(source)) {
                ancestors.insert(source);
            }
            const auto prior = registers.find(source);
            if (prior == registers.end()) {
                continue;
            }
            const Definition& def = prior->second;
            depth = std::max(depth, def.depth + 1);
            arithmetic = std::max(arithmetic, def.arithmetic + 1);
            ancestors.insert(def.ancestors.begin(), def.ancestors.end());
            for (auto it = def.loads.rbegin(); it != def.loads.rend(); ++it) {
                const std::size_t distance = index - *it;
                if (distance > near_distance) {
                    break;
                }
                consumed[*it] = true;
                ++result.near_edges;
                result.closest_use = std::min(distance, result.closest_use.value_or(distance));
            }
        }
        result.depth = std::max(result.depth, depth);
        const bool scalar_math = ins.arithmetic && ins.outputs.size() == 1;
        for (const Name dest : ins.outputs) {
            Definition& def = registers[dest];
            def.depth = depth;
            if (!ins.conditional) {
                const auto depends_on_dest = [&](Name operand) {
                    const auto src = registers.find(operand);
                    return operand == dest
                           || (src != registers.end() && src->second.ancestors.contains(dest));
                };
                const bool reduction = scalar_math
                                       && ins.independent_inputs
                                       && std::none_of(
                                           ins.independent_inputs->begin(),
                                           ins.independent_inputs->end(),
                                           depends_on_dest
                                       );
                def.reduction = reduction ? def.reduction + 1 : 0;
                def.arithmetic = scalar_math ? arithmetic : 0;
                extend(result.arithmetic, def.arithmetic, dest);
                extend(result.reduction, def.reduction, dest);
                def.ancestors = ancestors;
                def.loads.clear();
            } else {
                // A predicated write may leave any previous value live.
                def.ancestors.insert(ancestors.begin(), ancestors.end());
            }
            if (ins.load && (def.loads.empty() || def.loads.back() != index)) {
                def.loads.push_back(index);
            }
        }
    }
    for (std::size_t i = 0; i < consumed.size(); ++i) {
        if (consumed[i]) {
            result.near_loads.push_back(i);
        }
    }
    return result;
}
} // namespace proofline::dependencies
