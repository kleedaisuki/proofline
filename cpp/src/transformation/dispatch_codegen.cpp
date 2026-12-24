#include "dispatch_codegen.hpp"
#include "dispatch_specialization.hpp"
#include "proofline/semantics/source_map.hpp"

#include <algorithm>
#include <map>
#include <set>

namespace proofline::transformation::deploy::detail {
namespace {

using graph_fusion::DeviceSite;
using graph_fusion::join;
using kernels::KernelFamily;
using semantics::RefinedType;
using Strings = std::vector<std::string>;
using Number = std::optional<std::int64_t>;
using std::to_string;

std::string
tuple(std::span<const std::string> values) {
    return "(" + join(values) + (values.size() == 1 ? ",)" : ")");
}

// A producer's domain is available before its output storage exists. Reuse
// the incoming geometry for shape-preserving kernels, and substitute the
// right factor's output dimension for a matrix product.
struct Geometry {
    std::string shape, count, rank;
    std::string order; // A prior launch's compact physical order, if data-dependent.
};

std::string
tile_table(const DeviceSite& site, const Geometry& x) {
    const auto family = site.kernel.program.family;
    std::string key = family == KernelFamily::Gemm        ? x.count + " // " + x.shape + "[-1]"
                      : family == KernelFamily::Pointwise ? x.count
                                                          : x.shape + "[-1]";
    // The target table is finite. Select at a miss, never on a warm launch.
    Strings bounds, tiles;
    for (const auto& [limit, block, warps] : site.guard.buckets) {
        bounds.push_back(to_string(limit));
        tiles.push_back("(" + to_string(block) + ", " + to_string(warps) + ")");
    }
    return tuple(tiles) + "[_bucket(" + tuple(bounds) + ", " + key + ")]";
}

struct Body {
    std::string source;
    int indent{};

    void
    line(const std::string& value) {
        source.append(indent * 4, ' ');
        source += value + "\n";
    }
};

class Emitter {
    const Context& ctx;
    Region& region;
    const DeviceSite& first;
    std::vector<Helper>& helpers;
    Runtime runtime;
    std::vector<KernelCall> calls;
    Strings ports, tensors, outputs;
    std::map<std::string, RefinedType, std::less<>> proven;
    std::map<std::string, Geometry, std::less<>> geometry;
    std::set<std::string> checked;
    Body py;
    std::string cache;

    [[nodiscard]] Geometry
    domain(const std::string& port) const {
        if (const auto it = geometry.find(port); it != geometry.end())
            return it->second;
        return {port + ".shape", port + ".numel()", port + ".ndim"};
    }

    void
    add(std::string key, std::string code) {
        helpers.push_back({first.span.file, std::move(key), std::move(code), first.sidecar});
    }

    void
    folded(std::string property) {
        auto& features = region.boundary.folded;
        if (std::ranges::find(features, property) == features.end())
            features.push_back(std::move(property));
    }

    void
    install(const RegionLaunch& launch, const semantics::FunctionFacts* facts) {
        const DeviceSite& site = *launch.site;
        KernelCall call(launch, facts, runtime);
        for (std::size_t i = 0; i < call.count(); ++i) {
            const auto& port = launch.operands[i];
            proven.try_emplace(port, call.facts[i].invariant);
            if (!call.maps.empty() && !call.maps[i].shape.empty()) {
                Strings strides;
                for (auto stride : call.maps[i].strides)
                    strides.push_back(to_string(stride));
                folded(port + ".strides=" + tuple(strides));
            }
        }
        for (const auto port : call.materialize)
            folded(launch.operands[port] + ".materialize=contiguous");
        if (!call.output.shape.empty()) {
            Strings strides;
            for (auto stride : call.output.strides)
                strides.push_back(to_string(stride));
            folded(outputs.back() + ".strides=" + tuple(strides));
        }
        if (call.rotary)
            folded(site.key + ".rotary_rank=" + to_string(call.rotary->rank));
        runtime.layout |= call.strided;
        runtime.live_order |= call.live_order();
        runtime.reductions |= site.guard.max_width != 0;
        runtime.broadcast |= call.broadcast();
        if (call.tile.dynamic) {
            if (!runtime.direct)
                add("gpu.0.buckets", "from bisect import bisect_left as _bucket\n");
        } else
            folded(
                site.key
                + ".tile="
                + std::to_string(call.tile.block)
                + "x"
                + std::to_string(call.tile.warps)
            );

        const auto backend = runtime.triton ? kernels::Backend::Triton : kernels::Backend::Cuda;
        if (call.fixed_width)
            folded(site.key + ".width=" + to_string(*call.fixed_width));
        if (call.product.k)
            folded(site.key + ".k=" + to_string(*call.product.k));
        if (call.product.n)
            folded(site.key + ".n=" + to_string(*call.product.n));
        const auto generate = [&](const std::string& key) {
            return call.launcher(backend, key, runtime.direct);
        };
        const auto key = "k" + semantics::source_key(generate("shared"));
        call.name = "_launch_" + key;
        add("gpu.1." + key, generate(key));
        region.boundary.launches.push_back(site.key);
        region.boundary.kernels.push_back(key);
        calls.push_back(std::move(call));
    }

    // One observer row per original launch even if the tensor domain,
    // preparation and generated device program are shared.
    void
    counters() {
        for (const auto& call : calls) {
            const std::string backend = runtime.triton ? "triton" : "cuda";
            py.line(
                "_stats['"
                + call.site().key
                + "'] = dict(backend='"
                + backend
                + "', mode='"
                + runtime.mode
                + "', last=None, counts={}, hot_shapes={})"
            );
        }
    }

    void
    fail(std::string test, const std::string& reason) {
        if (test.empty() || !checked.insert(test).second)
            return;
        py.line("if " + test + ":");
        ++py.indent;
        if (runtime.instrument)
            for (const auto& call : calls)
                py.line("_record('" + call.site().key + "', 'reference:" + reason + "')");
        py.line("return None");
        --py.indent;
    }

    void
    fail_any(const Strings& tests, const std::string& reason) {
        std::string test = join(tests, " or ");
        if (test.size() > 84 && tests.size() > 1) {
            const auto next = "\n" + std::string(py.indent * 4 + 8, ' ') + "or ";
            test = "(" + join(tests, next) + ")";
        }
        fail(std::move(test), reason);
    }

    void
    observe(std::size_t n, bool warm) {
        if (!runtime.instrument)
            return;
        const auto& call = calls[n];
        const auto i = to_string(n);
        const std::string path = "path" + i;
        if (!warm) {
            const std::string backend =
                runtime.triton ? "('triton' if x0.is_cuda else 'triton_interpreter')" : "'cuda'";
            const auto tile = call.tile.dynamic
                                  ? "{block" + i + "}x{warps" + i + "}"
                                  : to_string(call.tile.block) + "x" + to_string(call.tile.warps);
            py.line(path + " = " + backend + " + f':graph:" + tile + "'");
        }
        py.line(
            "_record('"
            + call.site().key
            + "', "
            + (warm ? "ops[" + std::to_string(calls.size() + n) + "]"
                    : path + ", " + call.x() + ".shape")
            + ")"
        );
    }

    [[nodiscard]] std::string
    result() const {
        return outputs.size() == 1 ? outputs.front() : tuple(outputs);
    }

    void
    entry() {
        if (!first.linear) {
            py.line("if _compiling():");
            py.line("    return None");
            fail("_pl_execution_mode()", "execution_mode");
        }
        const auto& x = proven.at("x0");
        const auto gpu = runtime.triton ? " and not _INTERPRET" : "";
        std::string test = "type(x0) not in _PLAIN";
        if (x.cuda != true)
            test += std::string(" or (not x0.is_cuda") + gpu + ")";
        else
            folded("x0.cuda");
        fail(test, "device");
        if (first.dynamic_epsilon) {
            const auto& eps = ports.back();
            fail(
                "type("
                    + eps
                    + ") not in (int, float) or not 0 <= "
                    + eps
                    + " <= 3.4028234663852886e38",
                "epsilon"
            );
            py.line(eps + " = float(" + eps + ")");
        }
        py.line("inputs = " + tuple(tensors));
        py.line("ops = _lookup(" + cache + ", inputs)");
        py.line("if ops is not None:");
        ++py.indent;
        for (std::size_t n = 0; n < calls.size(); ++n) {
            py.line(
                outputs[n] + " = ops[" + to_string(n) + "](" + tuple(calls[n].launch.operands) + ")"
            );
            observe(n, true);
        }
        py.line("return " + result());
        --py.indent;
    }

    void
    device() {
        if (runtime.triton) {
            fail("triton is None", "backend_unavailable");
            fail(
                proven.at("x0").cuda == true
                    ? "_INTERPRET"
                    : "_INTERPRET and (x0.device.type != 'cpu' or x0.dtype != torch.float32)",
                "interpreter_domain"
            );
            if (runtime.interpreter_context) {
                py.line("if not _INTERPRET:");
                ++py.indent;
            }
        }
        fail("torch.version.hip", "device");
        py.line("major, minor = torch.cuda.get_device_capability(x0.device)");
        fail("major * 10 + minor < " + to_string(first.guard.min_sm), "architecture");
        if (runtime.interpreter_context)
            --py.indent;
        if (!runtime.triton)
            fail("not _available(major * 10 + minor)", "backend_unavailable");
    }

    void
    admission() {
        const auto dtype = semantics::element_name(ctx.settings.dtype);
        const auto torch_type = dtype == "bf16"   ? "bfloat16"
                                : dtype == "fp16" ? "float16"
                                                  : "float32";
        Strings types, dtypes, strides, sizes;
        for (const auto& port : tensors) {
            const auto& facts = proven.at(port);
            if (port != "x0")
                types.push_back(
                    "type(" + port + ") not in _PLAIN or " + port + ".device != x0.device"
                );
            if (facts.type.dtype != dtype)
                dtypes.push_back(port + ".dtype != torch." + torch_type);
            else
                folded(port + ".dtype=" + std::string(dtype));
            if (facts.contiguous != true)
                strides.push_back(port + ".layout != torch.strided");
            else
                folded(port + ".contiguous");
            strides.push_back(port + ".is_neg()");
            if (!elements(facts))
                sizes.push_back(
                    "not 0 < " + port + ".numel() <= " + to_string(kernels::Guard::max_elements)
                );
            else
                folded(port + ".numel");
        }
        fail_any(types, "tensor");
        fail_any(dtypes, "dtype");
        if (!first.linear)
            fail("torch.is_grad_enabled() and any(t.requires_grad for t in inputs)", "grad");
        fail_any(strides, "layout");
        fail_any(sizes, "index_width");
    }

    std::string
    strides(const std::string& port) {
        const auto found = geometry.find(port);
        if (found == geometry.end())
            return port + ".stride()";
        // Preflight asks for the producer's output geometry before allocating
        // it. This helper is linked only for a strided internal dependency.
        add("gpu.0.strides", R"PY(
def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    size = 1
    strides = []
    for axis in reversed(shape):
        strides.append(size)
        size *= axis
    return tuple(reversed(strides))
)PY");
        const auto& g = found->second;
        const auto dense = "_strides(" + g.shape + ")";
        return g.order.empty() ? dense : "(" + g.order + " or " + dense + ")";
    }

    void
    output_order(const KernelCall& call, const std::string& i) {
        // Project the layout dependencies of the expression, not its math.
        // Tensor operands vote in original operation order, which can differ
        // from the ABI port order. Constants never participate in ordering.
        const auto out = "out_strides" + i;
        py.line(out + " = None");
        py.line("if layout" + i + " is not None:");
        ++py.indent;
        Strings slots;
        for (const auto& port : call.launch.operands)
            slots.push_back("(" + domain(port).shape + ", " + strides(port) + ")");
        for (const auto& step : call.program.program) {
            Strings inputs;
            for (const auto index : step.inputs)
                if (!slots.at(index).empty())
                    inputs.push_back(slots.at(index));
            if (inputs.empty()) {
                slots.emplace_back();
            } else if (inputs.size() == 1 && inputs.front().starts_with("order_")) {
                slots.push_back(inputs.front());
            } else {
                const auto name = "order_" + i + "_" + to_string(slots.size());
                py.line(name + " = _elementwise(" + join(inputs) + ")");
                slots.push_back(name);
            }
        }
        const auto shape = domain(call.x()).shape;
        py.line(out + " = " + slots.back() + "[1]");
        py.line("layout" + i + " += (_mapping(" + shape + ", " + shape + ", " + out + "),)");
        --py.indent;
        geometry.at("v" + i).order = out;
    }

    void
    launch_domain(const KernelCall& call, const std::string& i) {
        const auto& site = call.site();
        const auto& kernel = site.kernel;
        const auto& program = call.program;
        const auto& values = call.launch.operands;
        const auto& x = call.x();
        const auto& facts = call.facts[0].invariant;
        const auto input = domain(x);
        if (kernel.rank && facts.rank != kernel.rank)
            fail(input.rank + " != " + to_string(*kernel.rank), "rank");
        else if (facts.rank)
            folded(x + ".rank=" + to_string(*facts.rank));
        if (kernel.width && width(facts) != Number(*kernel.width))
            fail(input.shape + "[-1:] != (" + to_string(*kernel.width) + ",)", "width");
        else if (const auto w = width(facts))
            folded(x + ".width=" + to_string(*w));

        Strings irregular;
        for (std::size_t n = 0; n < call.count(); ++n) {
            const auto& port = values[n];
            if (geometry.contains(port)) {
                const auto& g = geometry.at(port);
                if (!g.order.empty())
                    irregular.push_back(
                        "("
                        + g.order
                        + " is not None and "
                        + strides(port)
                        + " != _strides("
                        + g.shape
                        + "))"
                    );
            } else if (call.facts[n].invariant.contiguous != true)
                irregular.push_back("not " + port + ".is_contiguous()");
        }
        if (!call.strided)
            fail_any(irregular, "layout");

        if (program.family == KernelFamily::Gemm) {
            const auto prefix = site.prelude ? site.prelude->input_count : 1;
            const auto left = site.packed ? 1 : prefix;
            const auto w = domain(values.at(left));
            if ((!facts.rank || *facts.rank < 2) && !kernel.rank)
                fail(input.rank + " < 2", "rank");
            if (call.facts[left].invariant.rank != 2)
                fail(w.rank + " != 2", "rank");
            const auto k = w.shape + (program.transpose_b ? "[1]" : "[0]");
            const auto n = w.shape + (program.transpose_b ? "[0]" : "[1]");
            fail(
                input.shape + "[-1] != " + k + (site.packed ? " * " + to_string(prefix) : ""),
                "shape"
            );
            if (program.bias)
                fail(domain(values.at(left + 1)).shape + " != (" + n + ",)", "shape");
            for (std::size_t j = 1; j < left; ++j)
                fail(domain(values[j]).shape + " != " + input.shape, "prelude");
            const auto count = input.count + " // " + input.shape + "[-1] * " + n;
            fail(count + " > " + to_string(kernels::Guard::max_elements), "index_width");
            geometry["v" + i] =
                {"(" + input.shape + "[:-1] + (" + n + ",))", "(" + count + ")", input.rank};
            return;
        }
        const Geometry output{input.shape, input.count, input.rank};
        if (site.rotary) {
            geometry["v" + i + "[0]"] = output;
            geometry["v" + i + "[1]"] = output;
        } else
            geometry["v" + i] = output;
        if (site.guard.max_width) {
            const auto required = width(facts);
            if (!kernel.width && (!required || *required > site.guard.max_width)) {
                if (!facts.rank && !kernel.rank)
                    fail(input.rank + " == 0", "width");
                fail(input.shape + "[-1] > " + to_string(site.guard.max_width), "width");
            }
            if (program.bias)
                fail(
                    domain(values[call.count() - 1]).shape + " != " + input.shape + "[-1:]",
                    "weight"
                );
        }
        for (std::size_t n = 1; n < call.count() - program.bias; ++n) {
            const auto& peer = values[n];
            const auto other = domain(peer);
            if (input.shape == other.shape
                || (facts.type.shape
                    && facts.type.shape == call.facts[n].invariant.type.shape
                    && elements(facts))) {
                folded(peer + ".shape=" + x + ".shape");
                continue;
            }
            if (std::ranges::find(program.broadcast_inputs, n) != program.broadcast_inputs.end()) {
                if (!site.rotary) {
                    const auto test = other.shape
                                      + " != "
                                      + input.shape
                                      + " and not _span_of("
                                      + input.shape
                                      + ", "
                                      + other.shape
                                      + ")";
                    if (call.strided)
                        irregular.push_back("(" + test + ")");
                    else
                        fail(test, "broadcast");
                }
            } else {
                const auto [a, b] = std::minmax(other.shape, input.shape);
                fail(a + " != " + b, "broadcast");
            }
        }
        if (call.strided) {
            auto mapping = "_layout(" + tuple(values) + ")";
            if (std::ranges::any_of(values, [&](const auto& port) {
                    return geometry.contains(port);
                })) {
                Strings indices;
                for (const auto& p : values)
                    indices.push_back(
                        "_mapping(" + input.shape + ", " + domain(p).shape + ", " + strides(p) + ")"
                    );
                mapping = tuple(indices);
            }
            if (!site.rotary && irregular.empty()) {
                py.line("layout" + i + " = out_strides" + i + " = None");
                return;
            }
            py.line(
                "layout"
                + i
                + " = "
                + (site.rotary ? mapping
                               : mapping + " if " + join(irregular, " or ") + " else None")
            );
            if (call.live_order())
                output_order(call, i);
            fail(
                (site.rotary ? "" : "layout" + i + " is not None and ") + "None in layout" + i,
                "layout"
            );
        }
    }

    void
    prepare() {
        // Decide the entire region first. Even the final consumer can rule
        // out a schedule; a miss before launch must cost zero GPU work.
        Strings launches, saved;
        for (std::size_t n = 0; n < calls.size(); ++n) {
            const auto& call = calls[n];
            const auto i = to_string(n);
            launch_domain(call, i);
            std::string tile = call.tile.literal();
            if (call.tile.dynamic) {
                tile = "block" + i + ", warps" + i;
                py.line(tile + " = " + tile_table(call.site(), domain(call.x())));
            }
            auto layout = call.strided ? ", layout" + i : "";
            if (call.live_order())
                layout += ", out_strides" + i;
            launches.push_back(
                outputs[n]
                + ", launch"
                + i
                + " = "
                + call.name
                + "("
                + tuple(call.launch.operands)
                + ", "
                + tile
                + layout
                + ")"
            );
            saved.push_back("launch" + i);
        }
        const bool may_interpret = runtime.interpreter_context;
        py.line(
            may_interpret ? "with torch.cuda.device(x0.device) if x0.is_cuda else nullcontext():"
                          : "with torch.cuda.device(x0.device):"
        );
        ++py.indent;
        fail(
            may_interpret ? "x0.is_cuda and torch.cuda.is_current_stream_capturing()"
                          : "torch.cuda.is_current_stream_capturing()",
            "cold_capture"
        );
        for (const auto& launch : launches)
            py.line(launch);
        for (std::size_t n = 0; n < calls.size(); ++n) {
            observe(n, false);
            if (runtime.instrument)
                saved.push_back("path" + to_string(n));
        }
        py.line("_remember(" + cache + ", inputs, " + tuple(saved) + ")");
        py.line("return " + result());
        --py.indent;
    }

    static std::string
    direct_args(const KernelCall& call, Strings args) {
        for (const auto port : call.materialize)
            args[port] = "(" + args[port] + ").contiguous()";
        return tuple(args);
    }

    void
    emit_body() {
        if (!runtime.direct)
            py.line(cache + ": dict = {}");
        if (runtime.instrument)
            counters();
        Strings signature;
        for (const auto& port : ports)
            signature.push_back(
                port
                + (first.dynamic_epsilon && port == ports.back() ? ": float" : ": torch.Tensor")
            );
        std::string arguments = join(signature);
        if (arguments.size() + region.boundary.entry.size() > 86)
            arguments = "\n    " + join(signature, ",\n    ") + ",\n";
        py.line(
            "\ndef "
            + region.boundary.entry
            + "("
            + arguments
            + ")"
            + (runtime.direct && !runtime.instrument ? ":" : " -> Any:")
        );
        ++py.indent;
        if (runtime.direct) {
            const auto& call = calls.front();
            const auto args = direct_args(call, ports);
            const auto layout = call.strided ? ", _layout(" + args + ")" : "";
            const std::string invoke =
                call.name + "(" + args + call.tile.direct_arguments() + layout + ")";
            if (runtime.instrument) {
                py.line("v0 = " + invoke);
                if (call.tile.dynamic)
                    py.line(
                        "block0, warps0 = "
                        + kernels::emission::product_tile(
                            call.site().guard.buckets,
                            "x0.numel() // x0.shape[-1]"
                        )
                    );
                observe(0, false);
                py.line("return v0");
            } else {
                py.line("return " + invoke);
            }
        } else {
            entry();
            device();
            admission();
            prepare();
        }
        add("gpu.2." + region.boundary.entry, std::move(py.source));
    }

public:
    Emitter(const Context& context, Region& r, std::vector<Helper>& output)
        : ctx(context),
          region(r),
          first(*r.schedule.front().site),
          helpers(output),
          runtime(ctx.settings, r.phased),
          cache("_plans_" + first.key) {}

    std::optional<std::string>
    run(bool inline_static) {
        const auto& summaries = ctx.linked.functions;
        const auto it =
            std::ranges::find(summaries, region.boundary.symbol, &semantics::FunctionFacts::symbol);
        for (const auto& launch : region.schedule) {
            outputs.push_back("v" + to_string(outputs.size()));
            install(launch, it == summaries.end() ? nullptr : &*it);
        }
        for (std::size_t i = 0; i < region.boundary.inputs.size(); ++i)
            ports.push_back("x" + to_string(i));
        tensors = ports;
        if (first.dynamic_epsilon)
            tensors.pop_back();
        runtime.interpreter_context = runtime.triton && proven.at("x0").cuda != true;
        runtime.emit(first, helpers);
        if (runtime.direct && inline_static && !runtime.instrument) {
            const auto& call = calls.front();
            if (call.strided) {
                // Equal physical schedules use one geometry adapter. The
                // operands are evaluated once, before reading their strides.
                region.boundary.entry = "run_"
                                        + region.boundary.kernels.front()
                                        + "_"
                                        + to_string(call.tile.block)
                                        + "x"
                                        + to_string(call.tile.warps);
                emit_body();
                return first.alias
                       + "."
                       + region.boundary.entry
                       + "("
                       + join(first.arguments)
                       + ")";
            }
            region.boundary.entry = call.name;
            return first.alias
                   + "."
                   + call.name
                   + "("
                   + direct_args(call, first.arguments)
                   + call.tile.direct_arguments()
                   + ")";
        }
        emit_body();
        return {};
    }
};
} // namespace

std::optional<std::string>
emit_region(const Context& ctx, Region& region, bool inline_static, std::vector<Helper>& helpers) {
    return Emitter(ctx, region, helpers).run(inline_static);
}
} // namespace proofline::transformation::deploy::detail
