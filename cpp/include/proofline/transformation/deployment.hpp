#pragma once

#include "proofline/semantics/linkage.hpp"
#include "proofline/semantics/python_index.hpp"
#include "proofline/transformation/graph_fusion.hpp"
#include "proofline/transformation/machine_plan.hpp"
#include "proofline/transformation/tensor_ir.hpp"
#include "proofline/transformation/train_memory.hpp"

#include <memory>

namespace proofline::transformation::graph_fusion {
struct DeviceSite;
}

namespace proofline::transformation::deploy {

using semantics::Id;
using semantics::SourceSpan;
using semantics::python::Node;
using semantics::python::SourceFile;
using GraphPlans = std::map<std::string, std::vector<graph_fusion::Choice>>;

enum class Backend { Auto, Torch, Inductor, Triton, Cuda };

// How an exported program resolves its execution path. These settings
// affect publication, not semantic identity or workload linkage.
enum class Dispatch { Static, Multiversion, Adaptive };

struct Settings {
    Backend backend = Backend::Auto;
    bool inference{}, frozen{};
    std::string dtype = "fp32";
    std::string vendor;
    bool training{};
    // Mirror the deployed non-reentrant checkpoint runtime. The optional
    // price is per interval, above the work that reaches the device.
    bool checkpoint_early_stop{true};
    double checkpoint_us{};
    // Missing means the caller supplies the length to generate at runtime.
    std::optional<std::size_t> decode_steps;
    Dispatch dispatch = Dispatch::Multiversion;
    bool instrument_dispatch{};
    bool cuda_graphs{true};

    [[nodiscard]] bool
    allows_cuda_graphs() const {
        return cuda_graphs
               && !training
               && backend != Backend::Inductor
               && (vendor.empty() || vendor == "nvidia");
    }
};

// One original edge, even when it represents many slots of a ModuleList.
// Reusing the same receiver contributes calls but no additional owners.
struct Invocation {
    const semantics::CallEdge* edge;
    const semantics::FunctionFacts* summary;
    std::size_t count, owners;
    bool exact; // False when a container length is still symbolic.
};

// Each query borrows exactly one revision. Original definitions are available
// even outside the entry closure. The linked and optimized programs carry the
// workload-specific facts, not new identities for the original functions.
struct Context {
    std::span<const SourceFile> files;
    const semantics::python::Index& index;
    const semantics::Program& program;
    const semantics::Linkage& linked;
    const tensor_ir::Module& optimized;
    const rewrites::RewritePolicy& policy;
    const Settings& settings;
    const machine::Target* target;
    const GraphPlans* graph_plans{};

    Context(
        std::span<const SourceFile>,
        const semantics::python::Index&,
        const semantics::Program&,
        const semantics::Linkage&,
        const tensor_ir::Module&,
        const rewrites::RewritePolicy&,
        const Settings&,
        const machine::Target* = nullptr
    );
    [[nodiscard]] std::string_view text(SourceSpan) const;
    [[nodiscard]] const Node* node(SourceSpan, std::string_view kind = {}) const;
    [[nodiscard]] const Node* parent(const Node*) const;
    [[nodiscard]] std::string indent(SourceSpan) const;
    // Reserve all names beginning with this file-local identifier prefix.
    // torch_alias() is automatically imported only if an edit uses it.
    [[nodiscard]] std::string prefix(std::size_t file) const;
    [[nodiscard]] std::string torch_alias(std::size_t file) const;
    [[nodiscard]] bool reachable(std::string_view symbol) const;
    [[nodiscard]] std::span<const Invocation> invocations(std::string_view symbol) const;
    [[nodiscard]] const semantics::Function* function(std::string_view symbol) const;
    [[nodiscard]] const semantics::Member*
    member(std::string_view owner, std::string_view name) const;

private:
    struct Lookup;
    std::shared_ptr<Lookup> lookup_;
};

struct TextEdit {
    SourceSpan span;
    std::string replacement;
};

// Definition snippets are emitted once per (file, key), after the module
// docstring and future imports. Keys order declarations in the same file.
struct Helper {
    std::size_t file;
    std::string key, source;
    std::string sidecar; // Optional basename beside the defining Python module.
};

// A model snapshot can serve many independent generations. A request
// buffer survives decode steps but belongs to exactly one invocation.
enum class Retention { None, Model, Request };

struct Alternative {
    std::string name;
    std::vector<TextEdit> edits;
    std::vector<Helper> helpers;
    double gain{1};
    std::optional<machine::Cost> cost;
    std::string reason;
    // Paired latency difference from a lower-level decision. Dispatch and
    // setup are already included; a memory-saving plan may have a negative margin.
    std::optional<double> saving_us{};
    bool requested{};
    Retention retention{}; // The owner is known even at a symbolic extent.
    std::vector<train_memory::Segment> checkpoints;
    bool time_unknown{}; // A known footprint need not imply a known launch or capture price.
    // Original calls consumed on the optimized path. A replacement can
    // still reference the Python definition in its fallback expression.
    std::vector<Id> absorbed_calls;
    // Keep launch ports as data until the winning cuts are known. Several
    // independent candidates can then share one dispatch boundary.
    std::vector<std::shared_ptr<const graph_fusion::DeviceSite>> devices;
};

// Product operands after reassociation, at the caller's original spelling.
// A fused epilogue may then consume this order without parsing emitted code.
struct Product {
    Id root;
    std::string left, right;
};

// A shared definition can receive differently sized activations. Quotes
// follow the existing call edges; they never specialize the definition.
struct ActivationUse {
    const semantics::CallEdge* edge;
    std::vector<machine::Cost> costs; // Per visit: original, then each alternative in order.
};

// Keeping the original is always an alternative. One implementation can
// jointly change a definition and its consumers in several source files.
struct Family {
    std::string rule, symbol;
    SourceSpan anchor;
    std::vector<Alternative> alternatives;
    std::optional<machine::Cost> original;
    std::vector<Id> origins;
    std::optional<Product> product;
    std::vector<ActivationUse> activation_uses;
    bool time_unknown{}; // Baseline has a footprint but lacks a comparable latency.
};

using Families = std::vector<Family>;

[[nodiscard]] Families ssa_source(const Context&);
[[nodiscard]] Families standard_ops(const Context&);
[[nodiscard]] Families weights(const Context&);
[[nodiscard]] Families demand(const Context&);
[[nodiscard]] Families row_stream(const Context&);
[[nodiscard]] Families decode(const Context&);
[[nodiscard]] Families spatial(const Context&);
[[nodiscard]] Families train_memory(const Context&);
[[nodiscard]] Families graph_fusion(const Context&, std::span<const Family> ssa = {});

struct Selection {
    std::string rule, symbol;
    SourceSpan anchor;
    std::vector<Id> origins;
    machine::Decision decision;
    std::string reason;
    std::size_t calls{1}; // Modeled executions, not a count of retained snapshots.
    std::vector<std::vector<train_memory::Segment>> checkpoints; // Indexed by variant.
    Retention retention{}; // Owner of the selected implementation's state.
};

struct Modification {
    std::string site;
    TextEdit edit;
};

struct Revision {
    std::size_t file; // Owner of a new sibling, otherwise the original file.
    std::string sidecar;
    std::string text;
};

// Lowering-owned storage over the priced regions. A training tape survives
// later regions of its forward, whereas a snapshot survives the entire step.
struct Storage {
    double retained_bytes{}, workspace_bytes{};
    std::size_t priced_regions{}, unpriced_regions{};
    std::optional<double> checkpoint_saved_bytes, checkpoint_peak_bytes;

    [[nodiscard]] double
    peak_bytes() const {
        return retained_bytes + workspace_bytes;
    }
};

struct RetainedState {
    std::optional<double> model_bytes{0.}, request_bytes{0.};
};

struct DeviceRegion {
    std::string symbol, entry;
    SourceSpan location;
    std::vector<std::string> inputs, launches, kernels;
    std::vector<std::string> folded;
};

// Only the costs that differ at the call boundary. The same kernels run
// in both programs, so their arithmetic is absent from the comparison.
struct ReplayCost {
    std::string symbol;
    std::size_t operations;
    double input_bytes, output_bytes;
    double submission_us, boundary_us;

    [[nodiscard]] bool
    profitable() const {
        return submission_us > boundary_us;
    }
};

struct Plan {
    std::vector<Selection> decisions;
    std::vector<Modification> changes;
    std::vector<Revision> revisions;
    Storage storage;
    std::vector<DeviceRegion> device_regions;
    std::vector<std::string> replay_entries;
    std::vector<ReplayCost> replay_costs;

    // Split the winning deployment only. Portfolio search compares a
    // single request and needs just the aggregate resident amount.
    [[nodiscard]] RetainedState retained_state() const;
};

// Keep alternatives until cost and overlapping dataflow cuts can be
// considered together. Rendering is deterministic for the same revision.
[[nodiscard]] Plan select(const Context&, Families);
[[nodiscard]] Plan optimize(const Context&);
[[nodiscard]] std::string_view name(Backend);
[[nodiscard]] std::string_view name(Dispatch);

} // namespace proofline::transformation::deploy
