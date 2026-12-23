#include "../../src/transformation/standard_ops.hpp"

#include <cassert>

namespace {
using namespace proofline::semantics;
using proofline::transformation::deploy::is_last_axis_norm;

Term
literal(Id id, const char* type, const char* value) {
    return {.id = id, .op = "constant", .attributes = {{"kind", type}, {"value", value}}};
}

void
row_summary() {
    // The reduction lives in a helper while scaling and casts belong to
    // the caller. The row-demand pass and native op selection share this fact.
    Program program;
    program.models.push_back(
        {.symbol = "Scale",
         .members = {{.name = "gamma", .kind = "parameter", .type = {Shape{"n"}}}}}
    );
    program.functions.push_back(
        {.symbol = "Scale.unit",
         .owner = "Scale",
         .parameters = {"self", "v"},
         .terms =
             {{.id = 0, .op = "argument", .attributes = {{"name", "self"}}},
              {.id = 1, .op = "argument", .attributes = {{"name", "v"}}},
              {2, "square", {1}},
              literal(3, "int", "1"),
              {4, "neg", {3}},
              literal(5, "bool", "True"),
              {.id = 6,
               .op = "mean",
               .inputs = {2, 5, 4},
               .attributes = {{"keywords", "keepdim,dim"}}},
              literal(7, "float", "1e-6"),
              {8, "add", {6, 7}},
              {9, "rsqrt", {8}},
              {10, "mul", {1, 9}},
              {11, "return", {10}, Effect::Host}},
         .outputs = {10}}
    );
    program.functions.push_back(
        {.symbol = "Scale.forward",
         .owner = "Scale",
         .parameters = {"self", "x"},
         .terms =
             {{.id = 0, .op = "argument", .attributes = {{"name", "self"}}},
              {.id = 1, .op = "argument", .attributes = {{"name", "x"}}},
              {2, "float", {1}},
              {.id = 3,
               .op = "call_method",
               .inputs = {2},
               .effect = Effect::Opaque,
               .target = "Scale.unit",
               .receiver = "self"},
              {4, "type_as", {3, 1}},
              {.id = 5, .op = "parameter", .inputs = {0}, .attributes = {{"name", "gamma"}}},
              {6, "mul", {5, 4}},
              {7, "return", {6}, Effect::Host}},
         .outputs = {6}}
    );
    const Function& caller = program.functions[1];
    Function& helper = program.functions[0];
    assert(is_last_axis_norm(program, caller));
    assert(is_last_axis_norm(program, helper));
    helper.terms[3].attributes["value"] = "2";
    assert(!is_last_axis_norm(program, caller));
    helper.terms[3].attributes["value"] = "1";
    helper.terms[5].attributes["value"] = "False";
    assert(!is_last_axis_norm(program, caller));
    helper.terms[5].attributes["value"] = "True";
    helper.terms[2] = {2, "mul", {1, 1}};
    assert(is_last_axis_norm(program, caller));
    helper.terms[2].inputs[1] = 0;
    assert(!is_last_axis_norm(program, caller));
    helper.terms[2].inputs[1] = 1;
    program.models.front().members.front().type.shape = Shape{"sequence", "n"};
    assert(!is_last_axis_norm(program, caller));
    program.models.front().members.front().type.shape = Shape{"n"};
    helper.terms.push_back({12, "callback", {1}, Effect::Opaque});
    assert(!is_last_axis_norm(program, caller));
}
} // namespace

int
main() {
    row_summary();
}
