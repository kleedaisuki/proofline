#pragma once
#include <proofline/fleet.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings::training_fields {
namespace py = pybind11;
using namespace proofline::fleet;

struct Record {
    py::handle row;

    double
    number(const char* key) const {
        return row.attr(key).cast<double>();
    }

    Count
    integer(const char* key) const {
        return row.attr(key).cast<Count>();
    }

    bool
    flag(const char* key) const {
        return row.attr(key).cast<bool>();
    }
};

inline Pipeline
schedule(std::string_view label) {
    if (label == "1f1b")
        return Pipeline::simple;
    if (label == "interleaved_1f1b")
        return Pipeline::interleaved;
    if (label == "zero_bubble")
        return Pipeline::split_backward;
    if (label == "dualpipe")
        return Pipeline::bidirectional;
    throw std::invalid_argument("unrecognized pipeline");
}

inline Training
workload(py::handle run, py::handle policy) {
    const Record r{run}, p{policy};
    return {
        r.integer("ranks"),
        r.integer("sequence"),
        r.integer("batch"),
        r.integer("micro_batch"),
        r.integer("chunks"),
        r.number("skew"),
        r.number("efficiency"),
        {r.number("remat"), r.number("traffic"), r.number("stored"), r.number("weight_reads")},
        p.number("optimizer_bytes"),
        p.number("gradient_bytes"),
        p.number("duplicate_weights"),
        p.number("inflight_multiplier"),
        p.number("min_ep_share"),
        p.number("max_ep_share"),
        p.number("min_compute_fraction"),
        p.integer("min_overlap_sms"),
        p.integer("max_overlap_sms"),
        p.integer("overlap_divisor"),
        p.number("launches_per_layer"),
        p.number("ep_overlap"),
        p.number("ep_overlap_async"),
        p.number("dual_ep_overlap"),
        p.number("dual_ep_overlap_async"),
        p.number("compute_overlap"),
        p.number("tp_exposure"),
        p.number("sp_exposure"),
        p.number("cp_overlap"),
        p.number("pp_exposure"),
        p.number("sparse_bubble"),
        p.number("full_bubble"),
        p.number("dual_short_factor"),
        p.number("dp_overlap"),
        p.number("zero_overlap"),
        p.number("local_load"),
        p.number("remote_load"),
        p.number("contended_load"),
        p.number("tensor_load"),
        p.number("context_load"),
        p.number("pipeline_load")
    };
}

using LayoutRow = std::tuple<Count, Count, Count, Count, Count, int, std::string, bool, bool>;

inline Layout
layout(const LayoutRow& row) {
    const auto& [dp, tp, pp, cp, ep, zero, label, overlap, sp] = row;
    return {dp, tp, pp, cp, ep, zero, schedule(label), overlap, sp};
}
} // namespace proofline::bindings::training_fields
