proofline_service(semantics access)
proofline_service(semantics region)
proofline_service(semantics python_index NO_BINDING
  SOURCES src/semantics/python/syntax.cpp src/semantics/python/catalog.cpp
  HEADERS include/proofline/semantics/python/syntax.hpp include/proofline/semantics/python/catalog.hpp)
proofline_service(semantics python_lowering NO_BINDING
  SOURCES src/semantics/python_members.cpp src/semantics/python_operators.cpp
  HEADERS include/proofline/semantics/python/operators.hpp
          include/proofline/semantics/python/arguments.hpp)
proofline_service(semantics dimension NO_BINDING)
proofline_service(semantics tensor_facts NO_BINDING)
proofline_service(semantics linkage NO_BINDING
  SOURCES src/semantics/link_workload.cpp src/semantics/selection_facts.cpp
          src/semantics/refinement.cpp src/semantics/refinement_predicates.cpp
          src/semantics/refinement_transfer.cpp src/semantics/refinement_strides.cpp
  HEADERS include/proofline/semantics/refinement.hpp)
proofline_check(semantics semantics source_refinement)
target_sources(proofline_kernel
  PRIVATE src/semantics/source_map.cpp src/semantics/semantic_program.cpp
  PUBLIC FILE_SET HEADERS FILES
    include/proofline/semantics/source_span.hpp
    include/proofline/semantics/source_map.hpp
    include/proofline/semantics/semantic_program.hpp)
