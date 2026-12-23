cmake_minimum_required(VERSION 3.23)
file(READ "${catalogs}/defaults.json" defaults)
string(JSON ratio GET "${defaults}" graph sram_binding_ratio)
foreach(field IN ITEMS backward_work_ratio backward_traffic_ratio recurrent_l2_fraction)
  string(JSON ${field} GET "${defaults}" stages "${field}")
endforeach()
file(WRITE "${output}" "
#include <proofline/performance/analysis.hpp>
namespace proofline::performance {
double builtin_sram_ratio() noexcept { return ${ratio}; }
stages::Policy builtin_stage_policy() noexcept {
    return {${backward_work_ratio}, ${backward_traffic_ratio}, ${recurrent_l2_fraction}};
}
}
")
