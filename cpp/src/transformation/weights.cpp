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
constexpr std::string_view owner_cache = R"PY(
@P@legacy = not hasattr(@P@torch.compiler, 'is_compiling')
@P@compiling = @P@torch._utils.is_compiling if @P@legacy else @P@torch.compiler.is_compiling
@P@partition = hasattr(@P@torch.Tag, 'cudagraph_unsafe')

def @P@reload(owner, incompatible_keys):
    owner.@P@cache.clear()

def @P@snapshot(values, device):
    if device != 'cuda' or not @P@partition:
        return values
    # Register once, only while tracing the first cold CUDA recipe.
    from torch._dynamo.comptime import comptime
    def register(_):
        if not hasattr(@P@torch.ops.proofline_source, 'snapshot_v1'):
            @P@torch.library.custom_op(
                'proofline_source::snapshot_v1', @P@torch.clone, mutates_args=(),
                schema='(Tensor input) -> Tensor', tags=(@P@torch.Tag.cudagraph_unsafe,),
            ).register_fake(@P@torch.clone)
    comptime(register)
    # Only the cache owns this copy. Feeding it back into this iteration
    # could make it a passthrough output of a later CUDA graph partition.
    copy = @P@torch.ops.proofline_source.snapshot_v1.default
    return tuple(copy(t) if @P@torch.is_tensor(t) else t for t in values)

def @P@read(t):
    if not (@P@partition and @P@torch.is_tensor(t) and t.is_cuda):
        return t
    # A shared module can read its own snapshot again in the cold graph.
    # Consume its source instead. In a warm graph this is just an alias.
    from torch._dynamo.comptime import comptime
    view = @P@torch.ops.aten.alias.default(t)
    def use_source(ctx):
        dst = ctx.get_local('view').as_proxy().node
        src = dst.args[0]
        if src.op == 'call_function' and src.target == @P@torch.ops.proofline_source.snapshot_v1.default:
            dst.replace_input_with(src, src.args[0])
    comptime(use_source)
    return view
)PY";

constexpr std::string_view eligibility = R"PY(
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
        if layer.training or layer._forward_hooks or layer._forward_pre_hooks:
            return False
        # Dynamo 2.2 cannot inspect a module's instance dictionary.
        if @P@legacy and @P@compiling():
            if type(layer.forward) is not type(owner.forward):
                return False
        elif "forward" in layer.__dict__:
            return False
    return True
)PY";

// All static recipes take their owner first. Read its parameters only
// when preparing a snapshot; regular forward calls consume the value.
constexpr std::string_view frozen = R"PY(
def @P@cached(owner, key, build, x, *args):
    cache = getattr(owner, '@P@cache', None)
    if cache is None:
        owner.@P@cache = cache = {}
        owner._load_state_dict_post_hooks['@P@reload'] = @P@reload
    values = cache.get(key)
    if values is not None:
        return tuple(@P@read(t) for t in values) if @P@compiling() else values
    device = x.device.type
    if device == 'meta':
        values = build(owner, *args)
    else:
        with @P@torch.no_grad(), @P@torch.autocast(device, enabled=False):
            values = build(owner, *args)
    cache[key] = @P@snapshot(values, device) if @P@compiling() else values
    return values
)PY";

constexpr std::string_view live = R"PY(
def @P@cached(owner, key, build, tensors, config):
    compiling = @P@compiling()
    cache = getattr(owner, '@P@cache', None)
    if cache is None:
        owner.@P@cache = cache = {}
        if compiling:
            owner._load_state_dict_post_hooks['@P@reload'] = @P@reload
        else:
            owner.register_load_state_dict_post_hook(@P@reload)
    entry = cache.get(key)
    if entry is not None:
        sources, options, dtype, device, previous, prepared = entry
        if config == options and dtype == tensors[0].dtype and device == tensors[0].device:
            if compiling and @P@legacy:
                # Tensor identity is opaque to Dynamo 2.2; loads clear this entry.
                return prepared
            for i, t in enumerate(tensors):
                if t is not sources[i] or (not compiling and (previous is None or
                        (previous[i] is not None and t._version != previous[i]))):
                    break
            else:
                return tuple(@P@read(t) for t in prepared) if compiling else prepared
    versions = None if compiling else tuple(
        t._version if t is not None and not t.is_inference() else None for t in tensors
    )
    device = tensors[0].device.type
    if device == "meta":
        prepared = build(tensors, config)
    else:
        with @P@torch.autocast(device, enabled=False):
            prepared = build(tensors, config)
    saved = @P@snapshot(prepared, device) if compiling else prepared
    cache[key] = (tensors, config, tensors[0].dtype, tensors[0].device, versions, saved)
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
instantiate(const Context& context, Alternative& implementation, Entry entry) {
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
        const bool fixed = context.settings.dispatch == Dispatch::Static;
        if (!fixed && entry == Entry::Local) {
            auto& eligible = implementation.helpers
                                 .emplace_back(file, "weights.eligible", std::string(eligibility));
            bind(file, eligible.source);
        }
        auto& helper = implementation.helpers.emplace_back(
            file,
            "weights.cache",
            std::string(owner_cache) + std::string(fixed ? frozen : live)
        );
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
            weights_detail::instantiate(context, candidate, weights_detail::Entry::Local);
    return result;
}

} // namespace proofline::transformation::deploy
