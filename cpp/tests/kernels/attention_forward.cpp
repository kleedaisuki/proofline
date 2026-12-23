#include <proofline/kernels/attention_forward.hpp>

#include <cassert>

using namespace proofline::kernels::flash;
using proofline::expression::Expression;
using proofline::expression::Instruction;

namespace {
Expression
literal(double value) {
    return Expression("literal", {}, std::array{Instruction{"literal", value}});
}

Expression
read(const std::string& slot) {
    return Expression(slot, {slot}, std::array{Instruction{"load", 0.}});
}
} // namespace

int
main() {
    const Machine
        device{1e14, 1e13, 1e12, 1e12, 1e-6, 32e6, 32e6, 100000., 65536., 255., 128, 32, 64};
    const Policy
        p{0.85, 0.1, 64, 16, 40, 48, 48, 64, 32, 128, 128, 192, 32, 2, 16, 32, 64, 36, 0.75, 1.5};
    const std::array<unsigned, 2> rows{64, 16}, cols{64, 32}, threads{128, 256};
    const auto space = tile_space(rows, cols, threads, 64, false);
    const proofline::performance::AttentionAccounting
        costs(read("pairs"), read("masked"), literal(3), literal(4), literal(0));
    Forward req{};
    req.shape = {1, 8, 8, 2, 2, 1, 4096, 64, 64, 2};
    const auto decode = plan_forward(req, device, p, space, costs);
    assert(decode.group == 4 && decode.base_ctas == 2);
    assert(decode.tile.rows == 16 && decode.tile.threads == 128);
    assert(decode.split == 64 && decode.ctas == 128 && decode.wave == 1.);
    assert(decode.reduction == decode.partial_output + decode.lse + decode.output);
    assert(
        decode.main + decode.reduction == decode.unfused + 2 * (decode.lse + decode.partial_output)
    );
    assert(decode.work == 8 * 4096 && decode.reduction_ctas == 8);
    req.inference = false;
    req.shape.hv = 1;
    req.causal = true;
    req.masked = true;
    const auto mixed = plan_forward(req, device, p, space, costs);
    assert(mixed.group == 1 && mixed.split == 1 && mixed.pairs == 1);
    assert(mixed.key_group == 4 && mixed.value_group == 8);
    req.aliased_qk = true;
    const auto alias = plan_forward(req, device, p, space, costs);
    assert(alias.unfused == mixed.unfused && alias.main == mixed.main - 2 * 4096 * 64 * 2);
    req.aliased_qk = false;
    req.bottom_right = true;
    req.left = 2;
    req.native_sdpa = true;
    req.dropout = true;
    req.softcap = true;
    const std::array<Access, 2> ops{{{8192, 128}, {65536, 512}}};
    const auto window = plan_forward(req, device, p, space, costs, ops);
    assert(window.pairs == 3 && window.work == 3 * 8 + 1 + 3 + 4);
    assert(
        window.main == 8192 - 128 + 512 && window.output == 512 && window.unfused == 8192 + 65536
    );
    req.shape.nkv = 0;
    const auto empty = plan_forward(req, device, p, space, costs);
    assert(empty.empty && empty.main == 1024 && empty.work == 0 && empty.split == 1);
    req.shape.nkv = 1;
    req.shape.qk = 0;
    Machine small = device;
    small.shared = 1;
    const auto infeasible = plan_forward(req, small, p, space, costs);
    assert(!infeasible.empty && !infeasible.tile.feasible && infeasible.tile.occupancy == 0.);
}
