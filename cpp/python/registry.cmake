# Public type stubs define which other bridges must register first. Generate
# once at build time; loading a wheel never reads stubs or executes this tool.
set(registry "${CMAKE_CURRENT_BINARY_DIR}/registry.inc")
set(generator "${CMAKE_CURRENT_SOURCE_DIR}/../tools/native_registry.py")
set(stubs "")
set(modules "")
foreach(bridge IN LISTS bridges)
  get_filename_component(name "${bridge}" NAME_WE)
  list(APPEND modules "${name}")
  list(APPEND stubs "${CMAKE_CURRENT_SOURCE_DIR}/../proofline/_native/${name}.pyi")
endforeach()
# Track removals and reordering explicitly on generators where an altered
# argument list alone does not force the custom command to run.
set(manifest "${CMAKE_CURRENT_BINARY_DIR}/bridges.txt")
file(GENERATE OUTPUT "${manifest}" CONTENT "${modules}\n")
add_custom_command(
  OUTPUT "${registry}"
  COMMAND "${Python_EXECUTABLE}" -I -S "${generator}" "${registry}" ${modules}
  DEPENDS "${generator}" "${manifest}" ${stubs}
  VERBATIM)
target_sources(_native PRIVATE "${registry}")
