proofline_primitives(planning inference routing distributed training fleet)

target_sources(proofline_kernel
  PRIVATE src/planning/fleet/pipeline.cpp src/planning/fleet/queue.cpp src/planning/fleet/service.cpp
  PUBLIC FILE_SET HEADERS FILES
    include/proofline/inference_memory.hpp)
