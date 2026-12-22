#include "proofline/matching.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace proofline::witness {
namespace {
constexpr Vertex free_vertex = -1;

class Matching {
public:
    explicit Matching(Vertex size)
        : n(size),
          left(size, free_vertex),
          right(size, free_vertex),
          distance(size),
          cursor(size),
          parent(size) {
        queue.reserve(size);
    }

    void
    extend(const Adjacency& edges, bool left_first) {
        if (std::ssize(edges) != n) {
            throw std::invalid_argument("matching stages must have equal row counts");
        }
        for (const std::vector<Vertex>& row : edges) {
            for (Vertex v : row) {
                if (v < 0 || v >= n) {
                    throw std::invalid_argument("matching endpoint outside candidate partition");
                }
            }
        }
        if (left_first) {
            // Activation casting has an observable tie-break: preserve earlier
            // template choices whenever a shortest augmenting path allows it.
            for (Vertex u = 0; u < n; ++u) {
                if (left[u] == free_vertex) {
                    extend_one(edges, u);
                }
            }
            return;
        }
        // Layered search in the style of Hopcroft-Karp (doi:10.1137/0202019).
        // Keep all reachable layers to preserve the witness ordering of v2.
        while (layers(edges)) {
            std::fill(cursor.begin(), cursor.end(), 0);
            for (Vertex u = 0; u < n; ++u) {
                if (left[u] == free_vertex) {
                    extend_layered(edges, u);
                }
            }
        }
    }

    Pairs
    release() && {
        return {std::move(left), std::move(right)};
    }

private:
    // Matched edges already encode the right half of each alternating path.
    void
    flip(Vertex root, Vertex u, Vertex v) {
        while (true) {
            right[v] = u;
            v = std::exchange(left[u], v);
            if (u == root) {
                return;
            }
            u = parent[u];
        }
    }

    void
    extend_one(const Adjacency& edges, Vertex root) {
        std::fill(parent.begin(), parent.end(), free_vertex);
        parent[root] = root;
        queue.clear();
        queue.push_back(root);
        for (std::size_t i = 0; i < queue.size(); ++i) {
            const Vertex u = queue[i];
            for (Vertex v : edges[u]) {
                const Vertex mate = right[v];
                if (mate == free_vertex) {
                    flip(root, u, v);
                    return;
                }
                if (parent[mate] == free_vertex) {
                    parent[mate] = u;
                    queue.push_back(mate);
                }
            }
        }
    }

    bool
    layers(const Adjacency& edges) {
        queue.clear();
        for (Vertex u = 0; u < n; ++u) {
            distance[u] = n;
            if (left[u] == free_vertex) {
                distance[u] = 0;
                queue.push_back(u);
            }
        }
        bool found = false;
        for (std::size_t i = 0; i < queue.size(); ++i) {
            const Vertex u = queue[i];
            for (Vertex v : edges[u]) {
                const Vertex mate = right[v];
                if (mate == free_vertex) {
                    found = true;
                } else if (distance[mate] == n) {
                    distance[mate] = distance[u] + 1;
                    queue.push_back(mate);
                }
            }
        }
        return found;
    }

    void
    extend_layered(const Adjacency& edges, Vertex root) {
        Vertex u = root;
        while (true) {
            if (cursor[u] == edges[u].size()) {
                distance[u] = n;
                if (u == root) {
                    return;
                }
                u = parent[u];
                continue;
            }
            const Vertex v = edges[u][cursor[u]++];
            const Vertex mate = right[v];
            if (mate == free_vertex) {
                flip(root, u, v);
                return;
            }
            if (distance[mate] < n && distance[mate] == distance[u] + 1) {
                parent[mate] = u;
                u = mate;
            }
        }
    }

    Vertex n;
    std::vector<Vertex> left;
    std::vector<Vertex> right;
    std::vector<Vertex> distance;
    std::vector<std::size_t> cursor;
    std::vector<Vertex> parent;
    std::vector<Vertex> queue;
};
} // namespace

Pairs
match(const Adjacency& preferred, const Adjacency& relaxed, bool left_first) {
    Matching matching(std::ssize(preferred));
    matching.extend(preferred, left_first);
    if (!relaxed.empty()) {
        matching.extend(relaxed, left_first);
    }
    return std::move(matching).release();
}
} // namespace proofline::witness
