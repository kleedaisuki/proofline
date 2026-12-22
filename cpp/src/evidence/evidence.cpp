#include "proofline/evidence.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <unordered_map>

namespace proofline::evidence {
bool
valid_interval(const Interval& interval) noexcept {
    const auto [start, end] = interval;
    return std::isfinite(start) && std::isfinite(end) && start < end;
}

namespace {

void
coalesce_sorted(Intervals& intervals) {
    std::size_t count = 0;
    for (const auto& [start, end] : intervals) {
        if (count && start <= intervals[count - 1].second) {
            double& last = intervals[count - 1].second;
            last = std::max(last, end);
        } else {
            intervals[count++] = {start, end};
        }
    }
    intervals.resize(count);
}

double
duration(const Intervals& intervals) {
    double total = 0;
    for (const auto& [start, end] : intervals) {
        total += end - start;
    }
    return total;
}

// Each side has already been coalesced. Emit intersections without materializing a
// Cartesian product (a common case with simultaneous transfers on multiple streams).
template <class Emit>
void
intersect(const Intervals& left, const Intervals& right, Emit emit) {
    auto a = left.begin();
    auto b = right.begin();
    while (a != left.end() && b != right.end()) {
        const double start = std::max(a->first, b->first);
        const double end = std::min(a->second, b->second);
        if (start < end) {
            emit(start, end);
        }
        if (a->second < b->second) {
            ++a;
        } else {
            ++b;
        }
    }
}

double
overlap_sorted(const Intervals& left, const Intervals& right) {
    double total = 0;
    intersect(left, right, [&total](double start, double end) { total += end - start; });
    return total;
}

// Clip aggregate coverage *after* coalescing. A single event spanning thousands
// of disjoint windows must not generate thousands of intermediate samples.
class WindowIndex {
    Intervals windows_;
    std::vector<double> prefix_;

public:
    explicit WindowIndex(Intervals windows)
        : windows_(merge_intervals(std::move(windows))) {
        prefix_.reserve(windows_.size() + 1);
        prefix_.push_back(0);
        for (const auto& [start, end] : windows_) {
            prefix_.push_back(prefix_.back() + (end - start));
        }
    }

    [[nodiscard]] bool
    active() const noexcept {
        return !windows_.empty();
    }

    [[nodiscard]] double
    wall() const noexcept {
        return prefix_.back();
    }

    struct Visibility {
        double duration;
        bool clipped;
    };

    [[nodiscard]] Visibility
    visible(const Interval& interval) const {
        const auto [start, end] = interval;
        if (!active()) {
            return {end - start, false};
        }
        const auto first = std::upper_bound(
            windows_.begin(),
            windows_.end(),
            start,
            [](double point, const Interval& window) { return point < window.second; }
        );
        if (first == windows_.end() || first->first >= end) {
            return {0, true};
        }
        const double begin = std::max(first->first, start);
        if (end <= first->second) {
            return {end - begin, begin > start};
        }
        const auto last = std::prev(
            std::lower_bound(
                std::next(first),
                windows_.end(),
                end,
                [](const Interval& window, double point) { return window.first < point; }
            )
        );
        if (last == first) {
            return {first->second - begin, true};
        }
        const auto i = static_cast<std::size_t>(first - windows_.begin());
        const auto j = static_cast<std::size_t>(last - windows_.begin());
        const double middle = prefix_[j] - prefix_[i + 1];
        return {
            (first->second - begin) + middle + (std::min(end, last->second) - last->first),
            true
        };
    }

    [[nodiscard]] Intervals
    coverage(Intervals intervals) const {
        Intervals normalized = merge_intervals(std::move(intervals));
        if (!active()) {
            return normalized;
        }
        Intervals clipped;
        intersect(normalized, windows_, [&clipped](double start, double end) {
            clipped.emplace_back(start, end);
        });
        return clipped;
    }
};

} // namespace

Intervals
merge_intervals(Intervals intervals) {
    std::erase_if(intervals, [](const Interval& interval) { return !valid_interval(interval); });
    if (!std::is_sorted(intervals.begin(), intervals.end())) {
        std::sort(intervals.begin(), intervals.end());
    }
    coalesce_sorted(intervals);
    return intervals;
}

double
union_duration(Intervals intervals) {
    return duration(merge_intervals(std::move(intervals)));
}

double
overlap_duration(Intervals left, Intervals right) {
    return overlap_sorted(merge_intervals(std::move(left)), merge_intervals(std::move(right)));
}

Timeline
summarize(std::span<const Event> events, Intervals windows) {
    const WindowIndex index(std::move(windows));
    Timeline summary;
    summary.windowed = index.active();
    Intervals selected;
    Intervals other;
    std::unordered_map<std::size_t, std::size_t> groups;
    for (std::size_t i = 0; i < events.size(); ++i) {
        const Event& event = events[i];
        if (!valid_interval(event.interval)) {
            continue;
        }
        const auto [elapsed, clipped] = index.visible(event.interval);
        if (elapsed == 0) {
            continue;
        }
        const auto [it, inserted] = groups.try_emplace(event.label, summary.groups.size());
        if (inserted) {
            summary.groups.push_back({event.label, 0, 0});
        }
        Group& group = summary.groups[it->second];
        ++group.count;
        group.duration += elapsed;

        if (event.selected) {
            selected.push_back(event.interval);
            summary.selected_indices.push_back(i);
            summary.clipped |= clipped;
        } else {
            other.push_back(event.interval);
        }
    }
    selected = index.coverage(std::move(selected));
    other = index.coverage(std::move(other));
    summary.selected = duration(selected);
    summary.overlap = overlap_sorted(selected, other);

    if (!selected.empty()) {
        Intervals combined;
        combined.reserve(selected.size() + other.size());
        std::merge(
            selected.begin(),
            selected.end(),
            other.begin(),
            other.end(),
            std::back_inserter(combined)
        );
        coalesce_sorted(combined);
        other = std::move(combined);
    }
    summary.busy = duration(other);
    if (index.active()) {
        summary.wall = index.wall();
    } else if (!other.empty()) {
        summary.wall = other.back().second - other.front().first;
    }
    return summary;
}

Attribution
attribute(double measured, double staged, double canonical) {
    const double floor = std::min(measured, canonical);
    const double capped = std::clamp(staged, floor, measured);
    return {floor, capped - floor, measured - capped, canonical - floor};
}

} // namespace proofline::evidence
