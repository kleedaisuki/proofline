#include "gemm_adapter.hpp"
#include <proofline/kernels/gemm_search.hpp>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;
using namespace gemm_adapter;

GemmPolicy
gemm_policy(py::handle p) {
    using Axis = GemmPolicy::Axis;
    using Pairs = GemmPolicy::Pairs;
    using Thresholds = GemmPolicy::Thresholds;
    std::vector<Kind> modes;
    for (const auto& name : field<std::vector<std::string>>(p, "modes"))
        modes.push_back(lookup<Kind>(kinds, name));
    std::vector<Metric> ranking;
    for (const auto& name : field<std::vector<std::string>>(p, "ranking"))
        ranking.push_back(lookup<Metric>(metrics, name));
    return {
        field<Pairs>(p, "tiles"),
        field<Axis>(p, "block_k"),
        field<Axis>(p, "sync_stages"),
        field<Axis>(p, "async_stages"),
        field<Axis>(p, "warps"),
        field<Axis>(p, "specialized_warps"),
        field<Axis>(p, "split_k"),
        std::move(modes),
        field<Count>(p, "oversize_floor"),
        field<Count>(p, "oversize_multiple"),
        field<Count>(p, "specialize_min_stages"),
        field<Count>(p, "specialize_n_cap"),
        field<Count>(p, "pipeline_min_stages"),
        field<double>(p, "async_efficiency"),
        field<double>(p, "group_mma_shallow_efficiency"),
        field<double>(p, "group_mma_deep_efficiency"),
        field<Thresholds>(p, "issue_efficiency_by_area"),
        field<Thresholds>(p, "loop_efficiency_by_row_bytes"),
        field<Pairs>(p, "reference_m"),
        field<Pairs>(p, "reference_n"),
        field<Count>(p, "reference_m_default"),
        field<Count>(p, "reference_n_default"),
        std::move(ranking),
        locality(p),
        registers(p),
        field<Count>(p, "max_split_waves"),
        field<Count>(p, "barrier_bytes"),
        field<double>(p, "bandwidth_floor"),
        field<double>(p, "l2_workspace_fraction"),
        field<std::size_t>(p, "sample_limit"),
        field<double>(p, "dominance_epsilon_us")
    };
}

GemmPlanner
prepare(
    py::handle machine,
    py::handle cap,
    const std::array<Count, 3>& atom,
    double element,
    double rate,
    double cache_rate,
    double cache_bytes,
    double tmem,
    py::handle policy,
    py::handle shared
) {
    const GemmTarget target{
        schedule_adapter::machine(machine),
        atom,
        element,
        rate,
        cache_rate,
        cache_bytes,
        tmem,
        field<bool>(cap, "has_tmem"),
        field<bool>(cap, "has_cp_async"),
        field<bool>(cap, "has_tma"),
        field<bool>(cap, "has_wgmma") || field<bool>(cap, "has_tcgen05"),
        field<bool>(cap, "has_setmaxnreg"),
        field<layout::Bytes>(cap, "smem_banks"),
        field<layout::Bytes>(cap, "smem_bank_width_bytes")
    };
    BankPolicy banks{
        field<layout::Bytes>(shared, "alignment_bytes"),
        field<layout::Bytes>(shared, "max_vector_bytes"),
        field<layout::Bytes>(shared, "phase_lane_bytes"),
        {}
    };
    using NamedPermutation = std::pair<std::string, std::array<unsigned, 3>>;
    for (const auto& [name, bits] : field<std::vector<NamedPermutation>>(shared, "swizzles"))
        banks.permutations.emplace_back(name, layout::Swizzle{bits[0], bits[1], bits[2]});
    GemmPolicy options = gemm_policy(policy);
    py::gil_scoped_release release;
    return GemmPlanner(target, std::move(options), banks);
}

py::tuple
evaluate_plan(
    const GemmPlanner& planner,
    Count m,
    Count n,
    Count k,
    Count batch,
    Count max_registers,
    std::size_t top_k,
    bool split,
    bool stream,
    bool specialize,
    bool exhaustive
) {
    GemmPlan plan;
    {
        py::gil_scoped_release release;
        plan = planner.search(
            {m, n, k, batch, max_registers, top_k, split, stream, specialize, exhaustive}
        );
    }
    py::dict audits;
    for (const auto& audit : planner.audits()) {
        audits[py::int_(audit.k)] = py::dict(
            "recommended_mode"_a = audit.mode,
            "pad_elems_per_row"_a = audit.padding,
            "simulated_vec_bytes"_a = audit.vector_bytes,
            "unswizzled_col_conflict_way"_a = audit.before,
            "repaired_col_conflict_way"_a = audit.after,
            "xor_swizzle_conflict_free"_a = audit.after == 1,
            "evidence"_a = "DERIVED"
        );
    }
    return py::make_tuple(
        report(plan.ranking, plan.reference),
        plan.reference_m,
        plan.reference_n,
        plan.dominated_split,
        audits
    );
}
} // namespace

void
bind_gemm_search(py::module_& m) {
    py::class_<kernels::GemmDomain>(m, "GemmDomain")
        .def_readonly("witness", &kernels::GemmDomain::witness)
        .def(
            "__len__",
            [](const kernels::GemmDomain& domain) { return domain.enumeration.candidates.size(); }
        )
        .def_property_readonly(
            "attempted",
            [](const kernels::GemmDomain& domain) { return domain.enumeration.attempted; }
        )
        .def_property_readonly(
            "histogram",
            [](const kernels::GemmDomain& domain) { return domain.enumeration.histogram; }
        )
        .def(
            "points",
            [](const kernels::GemmDomain& domain) {
                py::list points;
                for (const auto& row : domain.enumeration.candidates)
                    points.append(
                        py::make_tuple(
                            row.latency_us,
                            row.smem_bytes / 1024.,
                            row.registers,
                            row.occupancy
                        )
                    );
                return points;
            }
        )
        .def("candidate", [](const kernels::GemmDomain& domain, std::size_t index) {
            const auto& row = domain.enumeration.candidates.at(index);
            py::dict description = tile(row.tile);
            description["group_m"] = row.group;
            description["schedule_kind"] = kinds[static_cast<std::size_t>(row.tile.strategy.kind)];
            return py::make_tuple(description, row.latency_us);
        });
    py::class_<kernels::GemmPlanner>(m, "GemmPlanner")
        .def(py::init(&prepare))
        .def("search", &evaluate_plan)
        .def(
            "feasibility",
            [](const kernels::GemmPlanner& planner,
               Count m,
               Count n,
               Count k,
               Count batch,
               Count registers,
               double minimum_occupancy,
               double floor_us,
               std::optional<double> target_us) {
                return planner.feasibility(
                    {m, n, k, batch, registers, 0},
                    {minimum_occupancy, floor_us, target_us}
                );
            },
            py::call_guard<py::gil_scoped_release>()
        );
}
} // namespace proofline::bindings
