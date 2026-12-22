proofline_primitives(evidence statistics calibration witness parity evidence ptx dependencies)

target_sources(proofline_kernel
  PRIVATE src/evidence/witness/matching.cpp
  PUBLIC FILE_SET HEADERS FILES
    include/proofline/matching.hpp)
