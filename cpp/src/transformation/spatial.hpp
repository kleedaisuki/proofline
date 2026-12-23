#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::strips {

using Size = std::size_t;

// Each output row j reads input rows [j*stride-before, j*stride+after].
// Padding at the physical bottom can differ from padding at the top.
struct Window {
    Size kernel{1}, stride{1}, before{}, after{}, bottom{};

    [[nodiscard]] Size
    outputs(Size input) const {
        return input + bottom > after ? (input + bottom - after - 1) / stride + 1 : 0;
    }
};

enum class Operator { Convolution, Activation, Shuffle };

struct Layer {
    Operator op{Operator::Activation};
    Window vertical{}, horizontal{};
    Size channels{}, groups{1};
    bool padded{}, inplace{}, reflect{};
};

struct Image {
    Size batch, channels, height, width;
    double element_bytes;
};

struct Tile {
    Size batch, rows; // Zero rows means the entire image along this axis.
    machine::Cost cost;
};

struct Plan {
    machine::Cost original;
    std::vector<Tile> options;
    Size stride{}, before{}, after{};
};

[[nodiscard]] Plan
price(const machine::Target* target, std::span<const Layer> layers, const Image& input);

} // namespace proofline::transformation::deploy::strips
