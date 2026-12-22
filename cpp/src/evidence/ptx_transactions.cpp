#include "transaction_graph.hpp"

namespace proofline::ptx {
TransactionAudit
check_transactions(
    const SiteProgram& program,
    std::span<const TransactionSite> sites,
    std::span<const std::size_t> spin_loops
) {
    using namespace transactions;
    TransactionAudit result;
    Barriers barriers;
    std::vector<BarrierId> expected, waited;
    Sites nodes;
    std::optional<std::size_t> previous;
    for (const Site& site : sites) {
        if (site.instruction >= program.size() || (previous && site.instruction <= *previous))
            throw std::invalid_argument("Transaction sites must be in program order");
        previous = site.instruction;
        if (site.min_issuers < 0 || (site.max_issuers && *site.max_issuers < 0))
            throw std::invalid_argument("Invalid transaction issuer count");
        if (site.kind == Kind::Synchronize)
            continue;
        if (site.kind != Kind::Init && site.kind != Kind::Deliver) {
            nodes.push_back(&site);
            result.instructions.push_back(site.instruction);
        }
        for (BarrierId id : site.barriers) {
            Barrier& barrier = barriers[id];
            barrier.id = id;
            switch (site.kind) {
            case Kind::Init: {
                const Limit value = site.operand && *site.operand > 0 ? site.operand : std::nullopt;
                if (!barrier.initialized)
                    barrier.count = value;
                else if (barrier.count != value)
                    barrier.count.reset();
                barrier.initialized = true;
                break;
            }
            case Kind::Expect:
                if (barrier.expects.empty())
                    expected.push_back(id);
                barrier.expects.push_back(&site);
                [[fallthrough]];
            case Kind::Arrive:
                barrier.produced = true;
                break;
            case Kind::Deliver:
                barrier.deliveries.push_back(&site);
                break;
            case Kind::Wait:
                if (barrier.waits.empty())
                    waited.push_back(id);
                barrier.waits.push_back(&site);
                break;
            case Kind::Synchronize:
                break;
            }
        }
    }
    if (nodes.empty())
        return result;
    Order order(program, sites, spin_loops);
    for (BarrierId id : expected)
        check_bytes(barriers.at(id), order, result);
    for (BarrierId id : waited) {
        const Barrier& barrier = barriers.at(id);
        if (!barrier.produced)
            for (const Site* site : barrier.waits)
                result.findings.push_back({Issue::NoProducer, site->instruction, id, {}, {}});
    }
    check_waits(nodes, barriers, order, result);
    return result;
}
} // namespace proofline::ptx
