#include "proofline/pareto.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace proofline::pareto {
namespace {
using Index = std::size_t;
using Values = std::span<const double>;
using Indices = std::vector<Index>;

struct Point {
    double x, y;
    Index index;
};

std::vector<Point>
by_x(Values data, Index columns) {
    std::vector<Point> points;
    points.reserve(data.size() / columns);
    for (Index i = 0; i < data.size(); i += columns) {
        points.push_back({data[i], data[i + 1], i / columns});
    }
    const auto less = [](const Point& a, const Point& b) { return a.x < b.x; };
    if (!std::is_sorted(points.begin(), points.end(), less))
        std::sort(points.begin(), points.end(), less);
    return points;
}

// With tolerance, dominance need not be transitive: even a dominated row
// can be the sole witness against another row. Sweep *all* points twice,
// once for each possible coordinate of strict improvement.
void
sweep2(Values data, Values eps, std::vector<bool>& dominated) {
    const std::vector<Point> points = by_x(data, 2);
    Index strict = 0;
    Index weak = 0;
    double strict_min = std::numeric_limits<double>::infinity();
    double weak_min = strict_min;
    for (const Point& p : points) {
        while (strict < points.size() && points[strict].x < p.x - eps[0])
            strict_min = std::min(strict_min, points[strict++].y);
        while (weak < points.size() && points[weak].x <= p.x + eps[0])
            weak_min = std::min(weak_min, points[weak++].y);
        dominated[p.index] = (strict != 0 && strict_min <= p.y + eps[1]) || weak_min < p.y - eps[1];
    }
}

// One-based Fenwick tree over the compressed y coordinates. Each prefix
// query gives the least z seen in that rectangle of the (x, y) plane.
// An empty rectangle is distinct from a point with infinite cost.
class PrefixMin {
    std::vector<std::optional<double>> minima;

public:
    explicit PrefixMin(Index size)
        : minima(size + 1) {}

    void
    insert(Index y, double z) {
        for (Index i = y + 1; i < minima.size(); i += i & (0 - i)) {
            if (minima[i] && *minima[i] <= z)
                break;
            minima[i] = z;
        }
    }

    template <class Less>
    bool
    matches(Index count, double z, Less compare) const {
        for (Index i = count; i > 0; i &= i - 1) {
            if (minima[i] && compare(*minima[i], z))
                return true;
        }
        return false;
    }
};

void
sweep3(Values data, Values eps, std::vector<bool>& dominated) {
    const std::vector<Point> points = by_x(data, 3);
    // Sorting y with its source position assigns all compressed ranks in a
    // linear pass, avoiding one random binary search per point at zero tolerance.
    Indices rank(points.size());
    std::vector<double> ys;
    ys.reserve(points.size());
    {
        std::vector<std::pair<double, Index>> by_y;
        by_y.reserve(points.size());
        for (Index i = 0; i < points.size(); ++i)
            by_y.emplace_back(points[i].y, i);
        std::sort(by_y.begin(), by_y.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        for (const auto& [y, i] : by_y) {
            if (ys.empty() || ys.back() != y)
                ys.push_back(y);
            rank[i] = ys.size() - 1;
        }
    }
    const auto lower = [&ys](double y) -> Index {
        return static_cast<Index>(std::lower_bound(ys.begin(), ys.end(), y) - ys.begin());
    };
    const auto upper = [&ys](double y) -> Index {
        return static_cast<Index>(std::upper_bound(ys.begin(), ys.end(), y) - ys.begin());
    };
    const auto z = [data](const Point& p) { return data[3 * p.index + 2]; };

    PrefixMin strict_min(ys.size()), weak_min(ys.size());
    Index strict = 0, weak = 0;
    const bool exact_y = eps[1] == 0;
    for (Index i = 0; i < points.size(); ++i) {
        const Point& p = points[i];
        while (strict < points.size() && points[strict].x < p.x - eps[0]) {
            strict_min.insert(rank[strict], z(points[strict]));
            ++strict;
        }
        while (weak < points.size() && points[weak].x <= p.x + eps[0]) {
            weak_min.insert(rank[weak], z(points[weak]));
            ++weak;
        }
        const Index y_le = exact_y ? rank[i] + 1 : upper(p.y + eps[1]);
        const Index y_lt = exact_y ? rank[i] : lower(p.y - eps[1]);
        // Test the three possible strict coordinates, respectively x, y, z.
        dominated[p.index] = strict_min.matches(y_le, z(p) + eps[2], std::less_equal<>{})
                             || weak_min.matches(y_lt, z(p) + eps[2], std::less_equal<>{})
                             || weak_min.matches(y_le, z(p) - eps[2], std::less<>{});
    }
}

// In higher dimensions use an implicit balanced k-d tree. A subtree's
// coordinate minima must jointly dominate the query for any witness to
// exist in the subtree. Only actual points can establish dominance.
class DominanceIndex {
    static constexpr Index leaf_size = 24;
    Values data, eps;
    Index width;
    Indices order;
    std::vector<double> minima;

    const double*
    row(Index index) const {
        return data.data() + index * width;
    }

    bool
    dominates(const double* a, const double* b) const {
        bool strict = false;
        for (Index j = 0; j < width; ++j) {
            if (a[j] > b[j] + eps[j])
                return false;
            strict |= a[j] < b[j] - eps[j];
        }
        return strict;
    }

    void
    build(Index node, std::span<Index> ids, Index axis) {
        double* low = minima.data() + node * width;
        if (ids.size() <= leaf_size) {
            std::fill_n(low, width, std::numeric_limits<double>::infinity());
            for (const Index i : ids) {
                const double* p = row(i);
                for (Index j = 0; j < width; ++j)
                    low[j] = std::min(low[j], p[j]);
            }
            return;
        }
        const Index mid = ids.size() / 2;
        std::nth_element(ids.begin(), ids.begin() + mid, ids.end(), [this, axis](Index i, Index j) {
            return row(i)[axis] < row(j)[axis];
        });
        const Index next = (axis + 1) % width;
        build(node * 2, ids.first(mid), next);
        build(node * 2 + 1, ids.subspan(mid), next);
        const double* children = minima.data() + node * 2 * width;
        for (Index j = 0; j < width; ++j)
            low[j] = std::min(children[j], children[j + width]);
    }

    bool
    search(Index node, std::span<const Index> ids, const double* p) const {
        if (!dominates(minima.data() + node * width, p))
            return false;
        if (ids.size() <= leaf_size)
            return std::any_of(ids.begin(), ids.end(), [this, p](Index i) {
                return dominates(row(i), p);
            });
        const Index mid = ids.size() / 2;
        return search(node * 2, ids.first(mid), p) || search(node * 2 + 1, ids.subspan(mid), p);
    }

public:
    DominanceIndex(Values rows, Values tolerance)
        : data(rows),
          eps(tolerance),
          width(eps.size()),
          order(data.size() / width),
          minima(2 * std::bit_ceil((order.size() + leaf_size - 1) / leaf_size) * width) {
        std::iota(order.begin(), order.end(), Index{0});
        build(1, order, 0);
    }

    bool
    dominated(Index i) const {
        return search(1, order, row(i));
    }
};
} // namespace

Indices
frontier(Values rows, Index columns, Values tolerance) {
    if (columns == 0 || rows.size() % columns != 0)
        throw std::invalid_argument("Pareto rows must have the same positive number of columns");
    if (!tolerance.empty() && tolerance.size() != columns)
        throw std::invalid_argument("Pareto tolerance must have one entry per column");
    for (const double value : tolerance)
        if (!std::isfinite(value) || value < 0)
            throw std::invalid_argument("Pareto tolerances must be finite and nonnegative");
    for (Index i = 0; i < rows.size(); ++i)
        if (std::isnan(rows[i]))
            throw std::invalid_argument(
                "NaN in Pareto row "
                + std::to_string(i / columns)
                + ", column "
                + std::to_string(i % columns)
            );
    if (rows.empty())
        return {};
    std::vector<double> zeros;
    if (tolerance.empty()) {
        zeros.resize(columns);
        tolerance = zeros;
    }
    const Index count = rows.size() / columns;
    std::vector<bool> dominated(count);
    if (columns == 1) {
        const double minimum = *std::min_element(rows.begin(), rows.end());
        for (Index i = 0; i < count; ++i)
            dominated[i] = minimum < rows[i] - tolerance[0];
    } else if (columns == 2) {
        sweep2(rows, tolerance, dominated);
    } else if (columns == 3) {
        sweep3(rows, tolerance, dominated);
    } else {
        const DominanceIndex index(rows, tolerance);
        for (Index i = 0; i < count; ++i)
            dominated[i] = index.dominated(i);
    }
    Indices result;
    for (Index i = 0; i < count; ++i)
        if (!dominated[i])
            result.push_back(i);
    return result;
}
} // namespace proofline::pareto
