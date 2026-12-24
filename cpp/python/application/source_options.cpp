#include "application/source_options.hpp"
#include "application/source_exchange.hpp"
#include "proofline/foundation/decimal_parse.hpp"
#include "proofline/resources/catalog.hpp"

#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::bindings::source {
namespace fs = std::filesystem;

namespace {

template <class T>
T
option(const py::dict& args, const char* key, T fallback = {}) {
    if (!args.contains(key) || args[key].is_none())
        return fallback;
    try {
        return args[key].cast<T>();
    } catch (const py::cast_error&) {
        throw std::invalid_argument(std::string("Invalid value for ") + key);
    }
}

std::string
trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t");
    if (first == text.npos)
        return {};
    return std::string(text.substr(first, text.find_last_not_of(" \t") + 1 - first));
}

std::string
take(std::string_view& text, char delimiter) {
    const auto end = text.find(delimiter);
    auto result = trim(text.substr(0, end));
    text.remove_prefix(end == text.npos ? text.size() : end + 1);
    return result;
}

semantics::InputTypes
input_types(py::handle value, bool members) {
    semantics::InputTypes inputs;
    if (PyDict_Check(value.ptr())) {
        for (auto [key, spec] : py::reinterpret_borrow<py::dict>(value))
            inputs.emplace(key.cast<std::string>(), read_type(spec));
        return inputs;
    }
    std::size_t slot = 0;
    for (const auto& text : value.cast<std::vector<std::string>>()) {
        std::string_view items(text);
        while (!items.empty()) {
            const auto arg = take(items, ';');
            std::string_view spec(arg);
            if (members && (!spec.contains('=') || spec.starts_with('=')))
                throw std::invalid_argument("Expected NAME=SHAPE for --member: " + arg);
            const auto name = spec.contains('=') ? take(spec, '=') : std::to_string(slot++);
            const auto shape = take(spec, ':');
            std::string_view dims(shape);
            if (dims.starts_with('[') && dims.ends_with(']'))
                dims = dims.substr(1, dims.size() - 2);
            semantics::ValueType type;
            type.shape.emplace();
            if (dims != "()")
                while (!dims.empty())
                    type.shape->push_back(take(dims, ','));
            type.dtype = trim(spec);
            if (!inputs.emplace(name, std::move(type)).second)
                throw std::invalid_argument(
                    std::string(members ? "Duplicate member " : "Duplicate input ") + name
                );
        }
    }
    return inputs;
}

std::string
dimension(std::string value) {
    // Both the CLI and the Python API can receive JSON-derived dimensions
    // such as "256.0". The symbolic shape language uses integer literals.
    const auto point = value.find('.');
    if (point != value.npos
        && point > 0
        && value.find_first_not_of("0123456789") == point
        && value.find_first_not_of('0', point + 1) == value.npos)
        value.resize(point);
    return value;
}

void
bind_dimensions(app::Request& request, py::handle values) {
    // Analysis evaluates the symbolic equations without specializing the
    // linked shapes. Link and optimize instead substitute the dimensions.
    const bool specialize = request.view == app::View::Link || request.view == app::View::Optimize;
    if (PyDict_Check(values.ptr())) {
        if (!specialize) {
            request.dimensions = values.cast<performance::Dimensions>();
            return;
        }
        for (auto [key, value] : py::reinterpret_borrow<py::dict>(values))
            request.link.bindings[key.cast<std::string>()] = dimension(py::str(value));
        return;
    }
    for (const auto& binding : values.cast<std::vector<std::string>>()) {
        std::string_view item(binding);
        const auto key = take(item, '=');
        const std::string value = trim(item);
        if (key.empty() || value.empty())
            throw std::invalid_argument("Expected NAME=VALUE for --bind: " + binding);
        if (specialize) {
            request.link.bindings[key] = dimension(value);
            continue;
        }
        const auto number = decimal::parse(value);
        if (!number)
            throw std::invalid_argument("Expected NAME=NUMBER for --bind: " + binding);
        request.dimensions[key] = *number;
    }
}

transformation::deploy::Backend
backend(std::string_view name) {
    using transformation::deploy::Backend;
    for (Backend value :
         {Backend::Auto, Backend::Torch, Backend::Inductor, Backend::Triton, Backend::Cuda})
        if (transformation::deploy::name(value) == name)
            return value;
    throw std::invalid_argument("Unknown deployment backend: " + std::string(name));
}

transformation::deploy::Dispatch
dispatch(std::string_view name) {
    using transformation::deploy::Dispatch;
    for (const Dispatch value : {Dispatch::Static, Dispatch::Multiversion, Dispatch::Adaptive})
        if (transformation::deploy::name(value) == name)
            return value;
    throw std::invalid_argument("Unknown deployment dispatch mode: " + std::string(name));
}

std::string
target_dtype(const std::string& requested, const semantics::InputTypes& inputs) {
    if (!requested.empty())
        return std::string(semantics::element_name(requested));
    // Index and mask tensors do not set the arithmetic format. Mixed floating
    // inputs leave the selection at the same default as untyped inputs.
    std::string_view format;
    for (const auto& [key, input] : inputs) {
        const auto dtype = semantics::element_name(input.dtype);
        if (!dtype.starts_with("fp")
            && !dtype.starts_with("float")
            && dtype != "bf16"
            && dtype != "tf32")
            continue;
        if (!format.empty() && format != dtype)
            return "fp32";
        format = dtype;
    }
    return format.empty() ? "fp32" : std::string(format);
}

std::optional<double>
memory_budget(const py::dict& args, const py::dict& profile) {
    constexpr auto key = "memory_budget";
    const auto& source = args.contains(key) && !args[key].is_none() ? args : profile;
    if (!source.contains(key) || source[key].is_none())
        return {};
    const auto invalid = [] {
        return std::invalid_argument(
            "Expected a nonnegative --memory-budget in bytes, e.g. 64KiB or 1.5GB"
        );
    };
    double bytes{};
    if (py::isinstance<py::str>(source[key])) {
        const auto text = trim(source[key].cast<std::string>());
        std::string_view remaining(text);
        const auto amount = decimal::consume(remaining);
        if (!amount)
            throw invalid();
        bytes = *amount;
        auto suffix = trim(remaining);
        for (char& c : suffix)
            if (c >= 'A' && c <= 'Z')
                c = static_cast<char>(c - 'A' + 'a');
        if (suffix.ends_with('b'))
            suffix.pop_back();
        if (!suffix.empty()) {
            constexpr std::string_view scales = "kmgtpe";
            const auto power = scales.find(suffix.front());
            if (power == scales.npos || (suffix.size() > 1 && suffix.substr(1) != "i"))
                throw invalid();
            bytes *= std::pow(suffix.size() > 1 ? 1024. : 1000., power + 1);
        }
    } else {
        bytes = option<double>(source, key);
    }
    if (!std::isfinite(bytes) || bytes < 0)
        throw invalid();
    return bytes;
}

transformation::machine::Objective
objective_of(const std::string& value) {
    using transformation::machine::Objective;
    if (value == "latency")
        return Objective::Latency;
    if (value == "memory")
        return Objective::Memory;
    throw std::invalid_argument("Unknown optimization objective: " + value);
}

void
read_programs(app::Request& request, const py::dict& programs) {
    for (const auto& [key, observation] : programs) {
        const auto name = key.cast<std::string>();
        if (!py::isinstance<py::dict>(observation))
            throw std::invalid_argument(
                "Expected profile.programs." + name + " to be a measurement"
            );
        const auto row = py::reinterpret_borrow<py::dict>(observation);
        auto& program = request.programs[name];
        program.us = option<std::optional<double>>(row, "us");
        program.peak_bytes = option<std::optional<double>>(row, "peak_bytes");
        const auto recipe = option<py::dict>(row, "recipe");
        program.objective = objective_of(option<std::string>(recipe, "objective", "latency"));
        program.memory_budget = memory_budget(recipe, {});
        program.choices = option<decltype(program.choices)>(recipe, "choices");
    }
}

void
configure_target(app::Request& request, const py::dict& args) {
    namespace machine = transformation::machine;
    const auto profile = option<py::dict>(args, "profile");
    request.settings.checkpoint_early_stop = option<bool>(
        profile,
        "checkpoint_early_stop",
        request.settings.backend != transformation::deploy::Backend::Inductor
    );
    request.gpu = option<std::string>(args, "gpu");
    if (request.gpu.empty())
        request.gpu = option<std::string>(profile, "gpu");
    const auto objective = option<std::string>(
        args,
        "objective",
        option<std::string>(profile, "objective", "latency")
    );
    const auto criterion = objective_of(objective);
    const auto budget = memory_budget(args, profile);
    if (request.gpu.empty() && profile.empty() && objective == "latency" && !budget)
        return;
    machine::Target& target = request.target.emplace();
    const auto& dtype = request.settings.dtype;
    if (!request.gpu.empty()) {
        const auto& preset = resources::builtin_target(request.gpu);
        request.settings.vendor = preset.device().vendor;
        target = machine::from_profile(preset, dtype, option<bool>(profile, "eager"));
    } else {
        // A measurements-only study can specify storage precision without
        // pretending that a bundled GPU describes the measured machine.
        const auto& catalog = resources::builtin_formats();
        const auto alias = catalog.aliases.find(dtype);
        const auto format =
            catalog.formats.find(alias == catalog.aliases.end() ? dtype : alias->second);
        if (format != catalog.formats.end())
            target.element_bytes =
                static_cast<std::size_t>(std::ceil(format->second.storage_bytes));
    }

    const auto number = [&](const char* key, double fallback) {
        const double value = option(profile, key, fallback);
        if (value < 0 || !std::isfinite(value))
            throw std::invalid_argument(std::string("Expected a nonnegative --profile ") + key);
        return value;
    };
    // Machine records can serialize counts as JSON 48 or 48.0.
    const auto count = [&](const char* key, std::size_t fallback) {
        const double value = number(key, static_cast<double>(fallback));
        if (value != std::floor(value)
            || value >= std::ldexp(1., std::numeric_limits<std::size_t>::digits))
            throw std::invalid_argument(std::string("Expected a whole --profile ") + key);
        return static_cast<std::size_t>(value);
    };
    request.settings.vendor = option(profile, "vendor", request.settings.vendor);
    request.settings.checkpoint_us = number("checkpoint_us", 0.);
    target.peak_flops = number("peak_flops", target.peak_flops);
    target.bandwidth = number("bandwidth", target.bandwidth);
    target.launch_us = number("launch_us", target.launch_us);
    target.host_launch_us = number("host_launch_us", target.host_launch_us);
    if (profile.contains("graph_capture_us") && !profile["graph_capture_us"].is_none())
        target.graph_capture_us = number("graph_capture_us", 0.);
    target.cache_bytes = number("cache_bytes", target.cache_bytes);
    target.cache_bandwidth = number("cache_bandwidth", target.cache_bandwidth);
    target.shared_bytes = number("shared_bytes", target.shared_bytes);
    target.scalar_flops = number("scalar_flops", target.scalar_flops);
    target.sms = count("sms", target.sms);
    target.element_bytes = count("element_bytes", target.element_bytes);
    target.reuse = count("reuse", request.settings.frozen ? 1024 : 1);
    target.dispatch_us = number("dispatch_us", target.dispatch_us);
    target.dram_seconds = number("dram_seconds", target.dram_seconds);
    target.minimum_gain = number("minimum_gain", target.minimum_gain);
    if (target.minimum_gain > 1)
        throw std::invalid_argument("Expected --profile minimum_gain in [0,1]");
    target.measurements = option<decltype(target.measurements)>(profile, "measurements");
    target.choices = option<decltype(target.choices)>(profile, "choices");
    target.objective = criterion;
    target.memory_budget = budget;
    target.peak_measurements =
        option<decltype(target.peak_measurements)>(profile, "peak_measurements");
    read_programs(request, option<py::dict>(profile, "programs"));

    // A lower shared-memory carveout also bounds one block's allocation.
    auto& limits = target.limits;
    if (limits.supported && profile.contains("shared_bytes") && target.shared_bytes > 0) {
        target.shared_bytes = std::min(target.shared_bytes, limits.smem_per_sm);
        limits.smem_per_sm = target.shared_bytes;
        limits.smem_per_cta = std::min(limits.smem_per_cta, limits.smem_per_sm);
    }
}

} // namespace

Options::Options(const py::dict& args)
    : stage(args["stage"].cast<std::string>()),
      text(option<bool>(args, "text")),
      diagnostics(option<bool>(args, "diagnostics")),
      library(option<bool>(args, "library")),
      emit_source(option<fs::path>(args, "emit_source")),
      emit_patch(option<fs::path>(args, "emit_patch")),
      project_root(option<fs::path>(args, "project_root")),
      root(option<fs::path>(args, "root")),
      output(option<fs::path>(args, "output")) {
    using app::View;
    using transformation::rewrites::Numerics;
    static const std::map<std::string, View> views{
        {"index", View::Index},
        {"extract", View::Extract},
        {"compile", View::Compile},
        {"link", View::Link},
        {"analyze", View::Analyze},
        {"optimize", View::Optimize}
    };
    const auto view = views.find(stage);
    if (view == views.end())
        throw std::invalid_argument("Unknown source command: " + stage);
    request.view = view->second;
    request.link.entry = option<std::string>(args, "entry");
    if (args.contains("inputs"))
        request.link.inputs = input_types(args["inputs"], false);
    if (args.contains("members"))
        request.link.members = input_types(args["members"], true);
    if (args.contains("bindings"))
        bind_dimensions(request, args["bindings"]);
    const std::string numerics = option<std::string>(args, "semantics", "exact");
    if (numerics == "algebraic")
        request.policy.numerics = Numerics::Algebraic;
    else if (numerics == "numerical")
        request.policy.numerics = Numerics::Numerical;
    else if (numerics != "exact")
        throw std::invalid_argument("Unknown numeric semantics: " + numerics);

    if (request.view != View::Optimize) {
        if (!emit_source.empty() || !emit_patch.empty())
            throw std::invalid_argument("Source export requires stage='optimize'");
        return;
    }
    auto& settings = request.settings;
    settings.backend = backend(option<std::string>(args, "backend", "auto"));
    settings.dispatch = dispatch(option<std::string>(args, "dispatch", "multiversion"));
    settings.instrument_dispatch = option<bool>(args, "instrument_dispatch");
    settings.cuda_graphs = option<bool>(args, "cuda_graphs", settings.cuda_graphs);
    settings.dtype = target_dtype(option<std::string>(args, "dtype"), request.link.inputs);
    settings.frozen = option<bool>(args, "frozen");
    const auto profile = option<py::dict>(args, "profile");
    settings.decode_steps = option<std::optional<std::size_t>>(args, "decode_steps");
    if (!settings.decode_steps)
        settings.decode_steps = option<std::optional<std::size_t>>(profile, "decode_steps");
    if (settings.decode_steps == 0)
        throw std::invalid_argument("Expected a positive integer for decode_steps");
    settings.inference =
        settings.frozen || option<bool>(args, "inference") || settings.decode_steps.has_value();
    settings.training = option<bool>(args, "training");
    if (settings.training && settings.inference)
        throw std::invalid_argument(
            "Choose --training or --inference/--frozen/--decode-steps for this deployment"
        );
    configure_target(request, args);
}

} // namespace proofline::bindings::source
