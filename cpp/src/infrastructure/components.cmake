# Native and Python consumers share the same bundled records. Generate typed
# initializers at build time, including on machines without a Python runtime.
function(proofline_catalog generator output)
  set(catalogs "${CMAKE_CURRENT_SOURCE_DIR}/../proofline/config/data")
  set(script "src/infrastructure/${generator}.cmake")
  set(result "${CMAKE_CURRENT_BINARY_DIR}/${output}")
  set(inputs ${ARGN})
  list(TRANSFORM inputs PREPEND "${catalogs}/")
  add_custom_command(
    OUTPUT "${result}"
    COMMAND "${CMAKE_COMMAND}" "-Dcatalogs=${catalogs}" "-Doutput=${result}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/${script}"
    DEPENDS "${script}" src/infrastructure/records.cmake src/infrastructure/kernel_fields.cmake ${inputs}
    VERBATIM)
  target_sources(proofline_kernel PRIVATE "${result}")
endfunction()

target_include_directories(proofline_kernel PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_sources(proofline_kernel
  PRIVATE src/infrastructure/catalog.cpp
  PUBLIC FILE_SET HEADERS FILES include/proofline/resources/catalog.hpp)
proofline_catalog(catalog catalog.inc devices.json formats.json defaults/hardware.json)
proofline_catalog(architecture architectures.inc architectures.json)
proofline_catalog(modeling modeling.cpp defaults.json)
proofline_catalog(kernel_catalog kernel.inc
  defaults.json defaults/commands.json schedules.json layout.json launch_policy.json)
proofline_catalog(attention_catalog attention_defaults.inc
  nongemm.json defaults/commands.json defaults.json)
proofline_catalog(moe_catalog moe_defaults.inc nongemm.json defaults/commands.json)
proofline_catalog(reduction_catalog reduction_defaults.inc nongemm.json defaults/commands.json)
proofline_catalog(deployment_catalog deployment_defaults.inc
  models.json model_formats.json devices.json formats.json quantization.json quantization_sweeps.json
  serving.json routing.json defaults/serving.json defaults/hardware.json defaults/commands.json defaults.json)

# Embed the launch runtime as source data. The SDK can emit standalone Python
# modules without spawning an interpreter or locating an installed package.
set(runtime "${CMAKE_CURRENT_SOURCE_DIR}/../proofline/compiler/specialization")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${runtime}/_dispatch.py" "${runtime}/cuda_runtime.py")
file(READ "${runtime}/_dispatch.py" kernel_dispatch)
file(READ "${runtime}/cuda_runtime.py" kernel_cuda)
configure_file(src/kernels/runtime.inc.in "${CMAKE_CURRENT_BINARY_DIR}/kernel_runtime.inc" @ONLY)
