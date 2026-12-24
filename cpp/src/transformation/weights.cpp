#include "weights.hpp"
#include "deployment_cost.hpp"

#include <algorithm>
#include <limits>
#include <set>

namespace proofline::transformation::deploy {
namespace weights_detail {

namespace {
// A frozen deployment keeps its original parameters: snapshots belong to
// their owning module, outside state_dict(). Eager writes have version
// counters. An exported compiled graph uses the fixed-weight contract and
// cache replacement on checkpoint load, train transitions and device moves.
constexpr std::string_view lifetime = R"PY(
# Only original parameters and buffers belong to the checkpoint.
# Derived weights are per-instance snapshots for frozen inference.
if hasattr(@P@torch.compiler, "is_compiling"):
    @P@compiling = @P@torch.compiler.is_compiling
else:
    # PyTorch 2.2 predates the public compiler query.
    from torch._dynamo import is_compiling as @P@compiling


def @P@reload(owner, incompatible_keys):
    owner.@P@cache.clear()


def @P@eligible(owner, *layers):
    if owner.training:
        cache = getattr(owner, '@P@cache', None)
        if cache:
            cache.clear()
        return False
    if @P@torch.is_grad_enabled():
        return False
    registry = @P@torch.nn.modules.module
    if registry._global_forward_hooks or registry._global_forward_pre_hooks:
        return False
    for layer in layers:
        if (layer.training or layer._forward_hooks or layer._forward_pre_hooks
                or "forward" in layer.__dict__):
            return False
    return True


def @P@cached(owner, key, build, tensors, config):
    compiling = @P@compiling()
    cache = getattr(owner, '@P@cache', None)
    if cache is None:
        owner.@P@cache = cache = {}
        if compiling:
            # A RemovableHandle mutates a process-wide counter. Dynamo can
            # capture a module-local registration under a private key instead.
            owner._load_state_dict_post_hooks['@P@reload'] = @P@reload
        else:
            owner.register_load_state_dict_post_hook(@P@reload)
    entry = cache.get(key)
    versions = None if compiling else tuple(
        t._version if t is not None and not t.is_inference() else None for t in tensors
    )
    if entry is not None:
        sources, options, dtype, device, previous, prepared = entry
        if (config == options and dtype == tensors[0].dtype and device == tensors[0].device
                and (compiling or previous == versions)
                and all(a is b for a, b in zip(sources, tensors))):
            return prepared
    # A deployment may alternate autocast and full precision. Only the
    # actual model operation should inherit the caller's autocast scope.
    device = tensors[0].device.type
    if device == "meta":
        prepared = build(tensors, config)
    else:
        with @P@torch.autocast(device, enabled=False):
            prepared = build(tensors, config)
    cache[key] = (tensors, config, tensors[0].dtype, tensors[0].device, versions, prepared)
    return prepared
)PY";

void
expand(std::string& code, std::string_view token, std::string_view value) {
    std::size_t offset = 0;
    while ((offset = code.find(token, offset)) != std::string::npos) {
        code.replace(offset, token.size(), value);
        offset += value.size();
    }
}

} // namespace

std::optional<Matrix>
matrix(const semantics::Term& term, const Actuals& actuals) {
    const auto it = actuals.find(term.id);
    const auto& shape = (it == actuals.end() ? term.type : it->second).shape;
    if (!shape || shape->empty())
        return {};
    Matrix result{1, extent(shape->back())};
    if (!result.cols)
        return {};
    for (std::size_t i = 0; i + 1 < shape->size(); ++i) {
        const auto n = extent((*shape)[i]);
        if (!n || result.rows > std::numeric_limits<std::size_t>::max() / n)
            return {};
        result.rows *= n;
    }
    return result;
}

std::optional<Estimate>
per_invocation(
    const Context& ctx,
    const std::string& symbol,
    Alternative& candidate,
    const std::function<std::optional<Estimate>(const Actuals&)>& estimate
) {
    const auto common = estimate({});
    if (!ctx.target && common)
        return common;
    std::size_t calls = 0, owners = 0;
    bool exact = true;
    InvocationPrice baseline, cached;
    for (const Invocation& site : ctx.invocations(symbol)) {
        const auto sample =
            common ? common : estimate(semantics::edge_types(*site.summary, *site.edge));
        if (!sample)
            return {};
        baseline.add(sample->baseline, site.count, site.owners);
        cached.add(sample->cached, site.count, site.owners);
        owners += site.owners;
        calls += site.count;
        exact &= site.exact;
    }
    if (!calls)
        return common;
    if (calls > 1)
        candidate.reason += "; mean over " + std::to_string(calls) + " linked calls";
    if (!exact)
        candidate.reason += "; storage per unresolved container slot";
    else if (owners > 1)
        candidate.reason += "; " + std::to_string(owners) + " static receivers";
    return Estimate{baseline.mean(), cached.mean()};
}

void
instantiate(const Context& context, Alternative& implementation) {
    implementation.retention = Retention::Model;
    std::set<std::size_t> files;
    const auto bind = [&](std::size_t file, std::string& source) {
        expand(source, "@P@torch", context.torch_alias(file));
        expand(source, "@P@", context.prefix(file) + "weights_");
    };
    for (auto& edit : implementation.edits) {
        bind(edit.span.file, edit.replacement);
        files.insert(edit.span.file);
    }
    for (auto& helper : implementation.helpers) {
        bind(helper.file, helper.source);
        files.insert(helper.file);
    }
    for (std::size_t file : files) {
        auto& helper =
            implementation.helpers.emplace_back(file, "weights.cache", std::string(lifetime));
        bind(file, helper.source);
    }
}

} // namespace weights_detail

Families
weights(const Context& context) {
    Families result;
    if (!context.settings.frozen || context.policy.numerics == rewrites::Numerics::Exact)
        return result;
    if (context.policy.eval_batch_norm)
        weights_detail::fold(context, result);
    weights_detail::merge(context, result);
    if (context.policy.shared_input)
        weights_detail::pack(context, result);
    for (Family& family : result)
        for (auto& candidate : family.alternatives)
            weights_detail::instantiate(context, candidate);
    return result;
}

} // namespace proofline::transformation::deploy
