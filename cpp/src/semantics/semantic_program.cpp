#include "proofline/semantics/semantic_program.hpp"

namespace proofline::semantics {

std::string_view
element_name(std::string_view spelling) {
    if (spelling.starts_with("torch."))
        spelling.remove_prefix(6);
    if (spelling == "float32" || spelling == "float")
        return "fp32";
    if (spelling == "float64" || spelling == "double")
        return "fp64";
    if (spelling == "float16" || spelling == "half")
        return "fp16";
    if (spelling == "bfloat16")
        return "bf16";
    if (spelling == "long")
        return "int64";
    if (spelling == "int")
        return "int32";
    if (spelling == "short")
        return "int16";
    return spelling;
}

} // namespace proofline::semantics
