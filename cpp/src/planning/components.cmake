proofline_primitives(planning inference routing distributed training fleet)
proofline_service(planning catalog NO_BINDING)
proofline_service(planning cluster_serving)
proofline_service(planning cluster_training)
proofline_service(planning deployment)
proofline_service(planning encoding)
proofline_service(planning launch_plan)
proofline_service(planning model_shape)
proofline_service(planning parallel)
proofline_service(planning post_training)
proofline_service(planning saturation)

target_sources(proofline_kernel
  PRIVATE src/planning/fleet/pipeline.cpp src/planning/fleet/queue.cpp src/planning/fleet/service.cpp
  PUBLIC FILE_SET HEADERS FILES
    include/proofline/inference_memory.hpp)
