#include "proofline/performance/semantic_analysis.hpp"
#include "proofline/semantics/dimension.hpp"

#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace proofline::performance {
namespace {

// Repeated sites (e.g. decoder layers) share the compiled formula and the
// evaluation for this binding. No cached value escapes to a different study.
class Frame {
public:
    explicit Frame(const Dimensions& dimensions)
        : dimensions_(dimensions) {}

    const Quantity&
    evaluate(const std::string& source) {
        const auto [it, fresh] = cache_.try_emplace(source);
        Quantity& result = it->second;
        if (!fresh)
            return result;
        result.source = source;
        result.tape = semantics::dimension_expression(source);
        if (!result.tape)
            return result;
        std::vector<double> args;
        for (const std::string& name : result.tape->names()) {
            const auto arg = dimensions_.find(name);
            if (arg == dimensions_.end())
                return result;
            args.push_back(arg->second);
        }
        try {
            result.value = result.tape->evaluate(args);
        } catch (const std::domain_error& error) {
            // A zero divisor at one shape is a failed site, not a reason to
            // abandon the remaining shape study or erase the equation.
            result.error = error.what();
        }
        return result;
    }

    WorkSite
    site(
        const std::string& symbol,
        const semantics::Term& term,
        const semantics::TensorFacts& facts
    ) {
        WorkSite site{symbol, term.id, term.block, {}, {}, "unknown"};
        bool invalid = false;
        bool unsupported = false;
        bool symbolic = false;
        const auto assess = [&](const std::string& source, bool constraint) {
            const Quantity& q = evaluate(source);
            invalid |= !q.error.empty() || (q.value && (constraint ? *q.value == 0 : *q.value < 0));
            unsupported |= !q.tape;
            symbolic |= !q.value;
            return q;
        };
        for (const std::string& text : facts.constraints)
            site.constraints.push_back(assess(text, true));
        if (!facts.flops.empty())
            site.flops = assess(facts.flops, false);
        if (invalid)
            site.status = "invalid";
        else if (unsupported)
            site.status = "unsupported";
        else if (symbolic)
            site.status = "symbolic";
        else if (site.flops)
            site.status = "known";
        if (site.flops && site.status != "known")
            site.flops->value.reset();
        return site;
    }

private:
    const Dimensions& dimensions_;
    std::unordered_map<std::string, Quantity> cache_;
};
} // namespace

std::vector<WorkSite>
analyze_semantics(const semantics::Linkage& linked, const Dimensions& dimensions) {
    for (const auto& [name, value] : dimensions) {
        if (!std::isfinite(value) || value < 0 || std::trunc(value) != value)
            throw std::invalid_argument("expected nonnegative integral dimension for " + name);
    }
    Frame frame(dimensions);
    std::unordered_map<std::string_view, const semantics::FunctionFacts*> summaries;
    for (const auto& summary : linked.functions)
        summaries.emplace(summary.symbol, &summary);
    std::vector<WorkSite> sites;
    for (const auto& function : linked.program.functions) {
        const auto& facts = summaries.at(function.symbol)->facts;
        for (const auto& term : function.terms) {
            const auto it = facts.find(term.id);
            if (it != facts.end())
                sites.push_back(frame.site(function.symbol, term, it->second));
        }
    }
    return sites;
}
} // namespace proofline::performance
