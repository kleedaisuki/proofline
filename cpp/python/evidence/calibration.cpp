#include <proofline/calibration.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_calibration(py::module_& m) {
    using namespace proofline::calibration;
    py::class_<Fit>(m, "Fit")
        .def_readonly("scale", &Fit::scale)
        .def_readonly("offset", &Fit::offset)
        .def_readonly("train_mape", &Fit::train_mape)
        .def_readonly("loo_mape", &Fit::loo_mape);
    py::class_<Scores>(m, "Scores")
        .def_readonly("raw_mape", &Scores::raw_mape)
        .def_readonly("median", &Scores::median)
        .def_readonly("affine", &Scores::affine);

    py::enum_<LaunchRegime>(m, "LaunchRegime")
        .value("GraphReplay", LaunchRegime::GraphReplay)
        .value("EagerHost", LaunchRegime::EagerHost)
        .value("EagerTritonPython", LaunchRegime::EagerTritonPython);

    py::enum_<DecisionAction>(m, "DecisionAction")
        .value("Accept", DecisionAction::Accept)
        .value("ProbeRecommended", DecisionAction::ProbeRecommended)
        .value("Reject", DecisionAction::Reject);

    py::class_<StepDemand>(m, "StepDemand")
        .def(
            py::init([](double t_compute_us,
                        std::array<double, 4> tier_t_us,
                        double t_span_us,
                        double t_reduction_us,
                        double launches,
                        double launch_base_us,
                        double triton_wrapper_us,
                        LaunchRegime regime) {
                return StepDemand{
                    t_compute_us,
                    tier_t_us,
                    t_span_us,
                    t_reduction_us,
                    launches,
                    launch_base_us,
                    triton_wrapper_us,
                    regime
                };
            }),
            py::arg("t_compute_us") = 0.0,
            py::arg("tier_t_us") = std::array<double, 4>{0.0, 0.0, 0.0, 0.0},
            py::arg("t_span_us") = 0.0,
            py::arg("t_reduction_us") = 0.0,
            py::arg("launches") = 1.0,
            py::arg("launch_base_us") = 1.0,
            py::arg("triton_wrapper_us") = 0.0,
            py::arg("regime") = LaunchRegime::GraphReplay
        )
        .def_readwrite("t_compute_us", &StepDemand::t_compute_us)
        .def_readwrite("tier_t_us", &StepDemand::tier_t_us)
        .def_readwrite("t_span_us", &StepDemand::t_span_us)
        .def_readwrite("t_reduction_us", &StepDemand::t_reduction_us)
        .def_readwrite("launches", &StepDemand::launches)
        .def_readwrite("launch_base_us", &StepDemand::launch_base_us)
        .def_readwrite("triton_wrapper_us", &StepDemand::triton_wrapper_us)
        .def_readwrite("regime", &StepDemand::regime);

    py::class_<ProgramDemand>(m, "ProgramDemand")
        .def(
            py::init([](std::string group_id, std::vector<StepDemand> steps) {
                return ProgramDemand{std::move(group_id), std::move(steps)};
            }),
            py::arg("group_id") = "",
            py::arg("steps") = std::vector<StepDemand>{}
        )
        .def_readwrite("group_id", &ProgramDemand::group_id)
        .def_readwrite("steps", &ProgramDemand::steps);

    py::class_<FitOptions>(m, "FitOptions")
        .def(
            py::init([](double reg_lambda,
                        double p_cm,
                        double p_mem,
                        double theta_min,
                        double theta_max,
                        double span_min,
                        double span_max,
                        int max_iterations,
                        double tolerance,
                        double paired_corr_scale) {
                return FitOptions{
                    reg_lambda,
                    p_cm,
                    p_mem,
                    theta_min,
                    theta_max,
                    span_min,
                    span_max,
                    max_iterations,
                    tolerance,
                    paired_corr_scale
                };
            }),
            py::arg("reg_lambda") = 0.03,
            py::arg("p_cm") = 2.0,
            py::arg("p_mem") = 8.0,
            py::arg("theta_min") = -1.5,
            py::arg("theta_max") = 1.5,
            py::arg("span_min") = -2.5,
            py::arg("span_max") = 1.5,
            py::arg("max_iterations") = 80,
            py::arg("tolerance") = 1e-7,
            py::arg("paired_corr_scale") = 1.1
        )
        .def_readwrite("reg_lambda", &FitOptions::reg_lambda)
        .def_readwrite("p_cm", &FitOptions::p_cm)
        .def_readwrite("p_mem", &FitOptions::p_mem)
        .def_readwrite("theta_min", &FitOptions::theta_min)
        .def_readwrite("theta_max", &FitOptions::theta_max)
        .def_readwrite("span_min", &FitOptions::span_min)
        .def_readwrite("span_max", &FitOptions::span_max)
        .def_readwrite("max_iterations", &FitOptions::max_iterations)
        .def_readwrite("tolerance", &FitOptions::tolerance)
        .def_readwrite("paired_corr_scale", &FitOptions::paired_corr_scale);

    py::class_<CalibratedProfile>(m, "CalibratedProfile")
        .def(py::init<>())
        .def_readwrite("theta", &CalibratedProfile::theta)
        .def_readwrite("cov", &CalibratedProfile::cov)
        .def_readwrite("p_cm", &CalibratedProfile::p_cm)
        .def_readwrite("p_mem", &CalibratedProfile::p_mem)
        .def_readwrite("sigma_res", &CalibratedProfile::sigma_res)
        .def_readwrite("paired_corr_scale", &CalibratedProfile::paired_corr_scale)
        .def_readwrite("reg_lambda", &CalibratedProfile::reg_lambda)
        .def_readwrite("n_samples", &CalibratedProfile::n_samples)
        .def_readwrite("n_groups", &CalibratedProfile::n_groups)
        .def_readwrite("train_mape_pct", &CalibratedProfile::train_mape_pct)
        .def_readwrite("group_loo_mape_pct", &CalibratedProfile::group_loo_mape_pct)
        .def_readwrite("converged", &CalibratedProfile::converged)
        .def_readwrite("iterations", &CalibratedProfile::iterations);

    py::class_<Prediction>(m, "Prediction")
        .def_readonly("us", &Prediction::us)
        .def_readonly("log_sigma", &Prediction::log_sigma)
        .def_readonly("log_grad", &Prediction::log_grad);

    py::class_<Comparison>(m, "Comparison")
        .def_readonly("pred_speedup", &Comparison::pred_speedup)
        .def_readonly("log_margin", &Comparison::log_margin)
        .def_readonly("paired_log_sigma", &Comparison::paired_log_sigma)
        .def_readonly("effective_min_gain", &Comparison::effective_min_gain)
        .def_readonly("action", &Comparison::action);

    m.def(
        "cross_validate",
        [](const std::vector<std::pair<double, double>>& values,
           double scale_min,
           double scale_max,
           double affine_min,
           double affine_max) {
            std::vector<Sample> samples;
            samples.reserve(values.size());
            for (const auto& [predicted, observed] : values) {
                samples.push_back({predicted, observed});
            }
            return cross_validate(samples, {scale_min, scale_max, affine_min, affine_max});
        },
        py::arg("samples"),
        py::arg("scale_min"),
        py::arg("scale_max"),
        py::arg("affine_min"),
        py::arg("affine_max"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "classify",
        [](const std::vector<std::tuple<std::size_t, double, std::optional<double>>>& values) {
            std::vector<Candidate> points;
            points.reserve(values.size());
            for (const auto& [domain, latency, memory] : values) {
                points.push_back({domain, latency, memory});
            }
            Frontier result = classify(points);
            return std::pair(std::move(result.optimal), std::move(result.dominated));
        },
        py::arg("points"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "predict",
        &predict,
        py::arg("model"),
        py::arg("program"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "compare",
        &compare,
        py::arg("model"),
        py::arg("reference"),
        py::arg("candidate"),
        py::arg("z_threshold") = 1.0,
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "fit_log_map",
        [](const std::vector<ProgramDemand>& programs,
           const std::vector<double>& observed_us,
           const FitOptions& options) { return fit_log_map(programs, observed_us, options); },
        py::arg("programs"),
        py::arg("observed_us"),
        py::arg("options") = FitOptions{},
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "group_loo_mape",
        [](const std::vector<ProgramDemand>& programs,
           const std::vector<double>& observed_us,
           const FitOptions& options) { return group_loo_mape(programs, observed_us, options); },
        py::arg("programs"),
        py::arg("observed_us"),
        py::arg("options") = FitOptions{},
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
