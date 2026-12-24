proofline_primitives(foundation expression pareto)
proofline_service(foundation decimal_parse NO_BINDING)
target_sources(proofline_kernel
  PRIVATE src/foundation/formula.cpp src/foundation/contraction.cpp
  PUBLIC FILE_SET HEADERS FILES
    include/proofline/formula.hpp
    include/proofline/foundation/contraction.hpp
    include/proofline/roofline.hpp
    include/proofline/topology.hpp
    include/proofline/decimal.hpp
    include/proofline/projection_lp.hpp)
