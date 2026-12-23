#pragma once

// Preferred entry points for an embedded application. Specialized consumers
// may include just the context header they need. The original kernel headers
// remain independently usable.
#include <proofline/application/engine.hpp>
#include <proofline/application/source.hpp>
#include <proofline/application/source_publication.hpp>
#include <proofline/evidence/paired.hpp>
#include <proofline/evidence/roundoff.hpp>
#include <proofline/formula.hpp>
#include <proofline/kernels/attention_catalog.hpp>
#include <proofline/kernels/kernel_catalog.hpp>
#include <proofline/kernels/moe_catalog.hpp>
#include <proofline/kernels/moe_search.hpp>
#include <proofline/kernels/reduction_catalog.hpp>
#include <proofline/kernels/stage_demands.hpp>
#include <proofline/kernels/tuning.hpp>
#include <proofline/performance/comparison.hpp>
#include <proofline/performance/resource_study.hpp>
#include <proofline/planning/deployment.hpp>
#include <proofline/transformation/deployment.hpp>
#include <proofline/transformation/graph_fusion.hpp>
#include <proofline/transformation/layout_study.hpp>
#include <proofline/transformation/selection.hpp>
#include <proofline/transformation/train_memory.hpp>
