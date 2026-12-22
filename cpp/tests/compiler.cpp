#include "proofline/compiler.hpp"

#include <array>
#include <stdexcept>

int
main() {
    using namespace proofline::compiler;
    using namespace proofline::expression;
    const std::vector<Instruction> work{{"literal", 2}, {"load", 0}, {"*", 0}};
    const Expression cost("2 * macs", {"macs"}, work);
    const std::array<Dimension, 7> chain{30, 35, 15, 5, 10, 20, 25};
    const ChainPlan plan = matrix_chain(chain, 0, cost, 1);
    if (plan.work != 30250 || plan.steps.size() != 5) {
        return 1;
    }

    const std::array<Product, 3> expression{{
        {4, 17, 7, 1, {}, {}},
        {7, 12, 3, 1, {}, {}},
        {4, 7, 3, 1, 0, 1},
    }};
    const std::vector<ProductTree> trees = plan_products(expression, 0, cost);
    if (trees.size() != 1
        || trees.front().dimensions != std::vector<Dimension>{4, 17, 7, 12, 3}
        || trees.front().leaves != std::vector<Edge>{{0, 0}, {0, 1}, {1, 0}, {1, 1}}) {
        return 2;
    }
    try {
        const std::array<Product, 1> cycle{{{4, 4, 4, 1, 0, {}}}};
        plan_products(cycle, 0, cost);
        return 3;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}
