proofline_primitives(evidence statistics calibration witness parity evidence ptx dependencies)
proofline_service(evidence attribution)
proofline_service(evidence autoloop)
proofline_service(evidence diagnosis SOURCES src/evidence/intervention.cpp HEADERS include/proofline/evidence/intervention.hpp)
proofline_service(evidence paired SOURCES src/evidence/signs.cpp)
proofline_service(evidence ptx_issuers)
proofline_service(evidence ptx_memory)
proofline_service(evidence ptx_program
  SOURCES src/evidence/registers/integer.cpp
  HEADERS include/proofline/evidence/ptx_integer.hpp)
proofline_service(evidence ptx_registers
    HEADERS include/proofline/evidence/ptx_induction.hpp
    SOURCES src/evidence/registers/arithmetic.cpp
            src/evidence/registers/induction.cpp
            src/evidence/registers/layout.cpp
            src/evidence/registers/predicates.cpp
            src/evidence/registers/floating.cpp
)
proofline_service(evidence ptx_sync)
proofline_service(evidence ptx_transactions
    SOURCES src/evidence/transaction_bytes.cpp src/evidence/transaction_waits.cpp)
proofline_service(evidence residual)
proofline_service(evidence roundoff SOURCES src/evidence/roundoff/arithmetic.cpp)
# Transfer equations use separately rounded products and sums. A hardware
# FMA is a different operation and has its own directed endpoint primitive.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" AND NOT MSVC)
  set_source_files_properties(src/evidence/roundoff.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()

target_sources(proofline_kernel
  PRIVATE src/evidence/witness/matching.cpp
  PUBLIC FILE_SET HEADERS FILES
    include/proofline/matching.hpp)
