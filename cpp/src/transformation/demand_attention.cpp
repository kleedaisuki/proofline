#include "demand_attention.hpp"
#include "source_syntax.hpp"

#include <limits>
#include <utility>

namespace proofline::transformation::deploy::tail {
namespace {

using semantics::Function;
using semantics::Term;
using Arguments = std::span<const Node* const>;

// Keep the full-demand path's call signature verbatim, including named
// query/key/value and scale or GQA options. Let Python bind optional operands
// once on the selected path. Dropout draws still cover the full score matrix.
std::string
suffix_helper(const std::string& name, const std::string& torch) {
    return "def "
           + name
           + R"py((attend, rows, rank, /, *args, **options):
    if not rows:
        return attend(*args, **options)
    return )py"
           + name
           + R"py(_suffix(attend, rows, rank, *args, **options)

def )py"
           + name
           + R"py(_suffix(
    attend, rows, rank, query, key, value,
    attn_mask=None, dropout_p=0.0, is_causal=False, **options
):
    # A positive-axis selector e.g. [:, -1:, :] could address heads in a
    # higher-rank invocation. Leave that selector to its original consumer.
    if rank and (query.ndim != rank or key.ndim > rank or value.ndim > rank):
        return attend(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                      is_causal=is_causal, **options)
    length = query.size(-2)
    if (rows >= length or dropout_p or
            (attn_mask is not None and (is_causal or attn_mask.__class__ is not )py"
           + torch
           + R"py(.Tensor))):
        output = attend(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                        is_causal=is_causal, **options)
        return output[..., -rows:, :]
    if is_causal:
        # PyTorch's original causal mask is upper-left aligned. The first
        # retained query has absolute index length - rows, even for L != S.
        offset = length - rows
        columns = key.size(-2)
        if offset + 1 < columns:
            attn_mask = query.new_ones((rows, columns), dtype=)py"
           + torch
           + R"py(.bool).tril_(offset)
    elif attn_mask is not None and attn_mask.ndim >= 2:
        attn_mask = attn_mask[..., -rows:, :]
    return attend(query[..., -rows:, :], key, value, attn_mask=attn_mask, is_causal=False, **options)
)py";
}

Arguments
arguments(const Context& context, const Term& term) {
    const Node* call = context.node(term.location, "Call");
    if (!call || term.attributes.contains("starred"))
        return {};
    Arguments args = call->children("args");
    if (term.receiver.empty() && !args.empty())
        args = args.subspan(1); // functional spelling: torch.reshape(input, shape)
    if (args.size() == 1 && (args[0]->kind == "Tuple" || args[0]->kind == "List"))
        return args[0]->children("elts");
    return args;
}

// An SDPA result has [..., head, token, width]. Follow an explicit
// [..., token, head, width] merge, not a reshape that changes token grouping.
bool
swaps_heads(const Context& context, const Term& term, int rank) {
    auto axis = [rank](const Node& n) {
        const auto value = integer(&n);
        return !value ? -1 : *value < 0 ? *value + rank : *value;
    };
    const auto dims = arguments(context, term);
    if (term.op == "transpose" && dims.size() == 2) {
        auto x = axis(*dims[0]), y = axis(*dims[1]);
        if (x > y)
            std::swap(x, y);
        return x == rank - 3 && y == rank - 2;
    }
    if (term.op != "permute" || dims.size() != static_cast<std::size_t>(rank))
        return false;
    for (int i = 0; i < rank; ++i) {
        const int expected = i == rank - 3 ? i + 1 : i == rank - 2 ? i - 1 : i;
        if (axis(*dims[i]) != expected)
            return false;
    }
    return true;
}

class AttentionPath {
public:
    AttentionPath(
        const Context& context,
        const Function& function,
        const Uses& uses,
        std::string_view count,
        std::size_t rank
    )
        : context_(context),
          function_(function),
          uses_(uses),
          count_(count),
          rank_(rank) {}

    bool
    narrow(const Term& root, Alternative& candidate, Id* attention_site) {
        const Term* current = &root;
        while (current && row_local(context_, function_, *current))
            current = producer(*current);
        if (current
            && (current->op == "view" || current->op == "reshape" || current->op == "flatten")) {
            current = merge_heads(*current);
            rank_ = 0; // The head merge establishes the rank of the consumer.
        }
        if (!current)
            return false;
        if (current->op == "phi" && current->inputs.size() == 3) {
            // E.g. fused attention on modern devices and a manual branch on
            // the rest. Crop the latter's result before rejoining the paths.
            const Term* hot = producer(*current, 1);
            const Term* cold = producer(*current, 2);
            if (!hot || !cold)
                return false;
            if (hot->op != "scaled_dot_product_attention")
                std::swap(hot, cold);
            if (cold->op == "scaled_dot_product_attention") {
                if (!narrow_call(*cold))
                    return false;
            } else {
                // A phi may reference a value evaluated before the branch.
                // Only edit an expression owned by the alternate arm.
                const Node* node = context_.node(cold->location);
                if (!syntax::contains(current->location, cold->location)
                    || !node
                    || (node->kind != "BinOp" && node->kind != "Call" && node->kind != "IfExp"))
                    return false;
                const std::string other = syntax::expression(context_, node);
                std::string axes;
                if (!rank_)
                    axes = "..., ";
                else
                    for (std::size_t i = 2; i < rank_; ++i)
                        axes += ":, ";
                const std::string suffix = other + "[" + axes + "-(" + count_ + "):, :]";
                edits_.push_back(
                    {cold->location, "(" + suffix + " if " + count_ + " else " + other + ")"}
                );
            }
            current = hot;
        }
        if (!narrow_call(*current))
            return false;
        if (attention_site)
            *attention_site = current->id;
        candidate.edits.insert(candidate.edits.end(), edits_.begin(), edits_.end());
        const auto file = current->location.file;
        const std::string name = context_.prefix(file) + "tail_sdpa";
        candidate.helpers.push_back(
            {file, name, suffix_helper(name, context_.torch_alias(file)), {}}
        );
        if (adjusts_extent_) {
            const auto mod = context_.prefix(file) + "builtins";
            candidate.helpers.push_back({file, mod, "import builtins as " + mod + "\n", {}});
        }
        return true;
    }

private:
    const Context& context_;
    const Function& function_;
    const Uses& uses_;
    std::string count_;
    std::size_t rank_;
    bool adjusts_extent_{};
    std::vector<TextEdit> edits_;

    const Term*
    producer(const Term& term, std::size_t operand = 0) const {
        if (term.inputs.size() <= operand)
            return nullptr;
        const auto id = term.inputs[operand];
        return uses_.users(id).size() == 1 ? &uses_.at(id) : nullptr;
    }

    bool
    shape_axis(const Term& extent, int rank, int from_end) const {
        const Node* node = context_.node(extent.location);
        if (!node || extent.inputs.empty())
            return false;
        const Term& owner = uses_.at(extent.inputs.front());
        const Node* axis = nullptr;
        if (extent.op == "getitem" && owner.op == "shape" && !owner.inputs.empty()) {
            if (node->kind == "Name") {
                const Node* unpack = context_.parent(node);
                if (!unpack)
                    return false;
                const auto fields = unpack->children("elts");
                const auto offset = static_cast<std::size_t>(from_end);
                return fields.size() >= offset && fields[fields.size() - offset] == node;
            }
            axis = node->child("slice");
        } else if (extent.op == "size") {
            const auto dims = arguments(context_, extent);
            if (dims.size() == 1)
                axis = dims.front();
        }
        const auto dim = integer(axis);
        if (!dim)
            return false;
        const auto& shape =
            (extent.op == "size" ? owner : uses_.at(owner.inputs.front())).type.shape;
        if (*dim == -from_end)
            return true;
        // The source is commonly either the projection input [..., T, C]
        // or the split query [..., H, T, D].
        return shape ? *dim == static_cast<int>(shape->size()) - from_end
                     : *dim == rank - from_end - 1 || *dim == rank - from_end;
    }

    // Reshaping [B,T,H,D] to [B,T,H*D] preserves the row domain. Grouping
    // tokens as [B,T//2,2*H*D] does not, even if a dimension is inferred.
    bool
    sequence_extent(const Term& reshape, int rank, bool inferred) const {
        if (reshape.inputs.size() < 2)
            return false;
        auto ids = std::span(reshape.inputs).subspan(1);
        if (ids.size() == 1)
            ids = uses_.at(ids.front()).inputs;
        if (ids.size() != static_cast<std::size_t>(rank - 1))
            return false;
        if (!inferred)
            return shape_axis(uses_.at(ids[ids.size() - 2]), rank, 2);
        const Term& width = uses_.at(ids.back());
        if (width.op != "mul" || width.inputs.size() != 2)
            return shape_axis(width, rank, 1);
        const Term& first = uses_.at(width.inputs[0]);
        const Term& second = uses_.at(width.inputs[1]);
        return (shape_axis(first, rank, 3) && shape_axis(second, rank, 1))
               || (shape_axis(second, rank, 3) && shape_axis(first, rank, 1));
    }

    const Term*
    merge_heads(const Term& reshape) {
        const auto dims = arguments(context_, reshape);
        int rank = static_cast<int>(dims.size()) + 1;
        const Node* rows = nullptr;
        if (reshape.op == "flatten") {
            if (dims.empty())
                return nullptr;
            const auto start = integer(dims[0]);
            if (!start
                || (*start < 1 && *start != -2)
                || *start > std::numeric_limits<int>::max() - 2)
                return nullptr;
            rank = *start == -2 ? (rank_ ? static_cast<int>(rank_) + 1 : 4) : *start + 2;
            if (dims.size() > 1 && integer(dims[1]) != -1 && integer(dims[1]) != rank - 1)
                return nullptr;
        } else {
            if (dims.size() < 2)
                return nullptr;
            rows = dims[dims.size() - 2];
        }
        if (rank_ && rank_ != static_cast<std::size_t>(rank - 1))
            return nullptr;
        const Term* reorder = producer(reshape);
        if (reorder && reorder->op == "contiguous")
            reorder = producer(*reorder);
        if (!reorder || !swaps_heads(context_, *reorder, rank))
            return nullptr;
        const Term* heads = producer(*reorder);
        if (heads && heads->op == "contiguous")
            heads = producer(*heads);
        if (!heads)
            return nullptr;
        if (heads->type.shape) {
            const auto& before = *heads->type.shape;
            if (before.size() != static_cast<std::size_t>(rank))
                return nullptr;
            if (reshape.type.shape) {
                const auto& after = *reshape.type.shape;
                if (after.size() + 1 != before.size()
                    || before[before.size() - 2] != after[after.size() - 2])
                    return nullptr;
            }
        }
        if (rows) {
            const bool inferred = integer(rows) == -1;
            if ((!heads->type.shape || !reshape.type.shape)
                && !sequence_extent(reshape, rank, inferred))
                return nullptr;
            if (!inferred) {
                const std::string size(context_.text(rows->location));
                const std::string min = context_.prefix(rows->location.file) + "builtins.min(";
                adjusts_extent_ = true;
                edits_.push_back(
                    {rows->location,
                     "(" + min + count_ + ", " + size + ") if " + count_ + " else " + size + ")"}
                );
            }
        }
        return heads;
    }

    bool
    narrow_call(const Term& term) {
        if (term.op != "scaled_dot_product_attention" || !term.location.known())
            return false;
        const Node* call = context_.node(term.location, "Call");
        const Node* fn = call ? call->child("func") : nullptr;
        if (!fn || fn->dotted().empty())
            return false;
        const auto original = context_.text(term.location);
        // Change just the call prefix; keep the original argument bytes,
        // comments and any independent edits to their computation.
        std::size_t open = fn->location.end - term.location.begin;
        while (open < original.size() && original[open] != '(') {
            if (original[open] == '#') {
                open = original.find_first_of("\r\n", open);
                if (open == original.npos)
                    return false;
            } else {
                ++open;
            }
        }
        if (open >= original.size())
            return false;
        const std::string name = context_.prefix(term.location.file) + "tail_sdpa";
        const SourceSpan prefix{
            term.location.file,
            term.location.begin,
            term.location.begin + open + 1
        };
        std::string replacement = name + "(" + std::string(original.substr(0, open)) + ", ";
        replacement.append(count_).append(", ").append(std::to_string(rank_)).append(", ");
        edits_.push_back({prefix, std::move(replacement)});
        return true;
    }
};

} // namespace

bool
attention(
    const Context& context,
    const Function& function,
    const Uses& uses,
    const Term& root,
    std::string_view count,
    std::size_t rank,
    Alternative& candidate,
    Id* attention_site
) {
    return AttentionPath(context, function, uses, count, rank)
        .narrow(root, candidate, attention_site);
}

} // namespace proofline::transformation::deploy::tail
