#include "source_patch.hpp"

#include <algorithm>
#include <array>
#include <ostream>
#include <string_view>
#include <vector>

namespace proofline::application::source {
namespace {

using Lines = std::vector<std::string_view>;
constexpr std::size_t context = 3;

Lines
lines(std::string_view bytes) {
    // Git uses LF as the sole delimiter. Keep it in the view so an edit
    // changing only the final newline is still a changed line.
    Lines result;
    while (!bytes.empty()) {
        const std::size_t end = bytes.find('\n');
        const std::size_t count = end == bytes.npos ? bytes.size() : end + 1;
        result.push_back(bytes.substr(0, count));
        bytes.remove_prefix(count);
    }
    return result;
}

struct Point {
    std::size_t a{}, b{};
    bool operator==(const Point&) const = default;
};

struct Range {
    Point begin, end;
};

// Myers' edit wavefront, with a bounded trace even when an entire file
// changes. Each step deletes one old line or inserts one new one, then
// consumes a run of equal lines. Only these runs need predecessor links.
struct Path {
    Point at;
    std::size_t last{};
};

struct Run {
    Range equal;
    std::size_t previous;
};

// A generated helper can be longer than the entire edit window. When
// the wavefront reaches only isolated matches (often blank lines), look
// for a whole run of context instead. Advancing either side arbitrarily
// could lose all subsequent anchors, turning two edits into a full rewrite.
Point
rejoin(const Lines& a, const Lines& b, Point p, Point end) {
    // Keep scratch space bounded even for two wholly unrelated files.
    // Hashes only nominate anchors; compare their actual bytes before use.
    constexpr std::size_t slots = 16384;
    std::vector<Point> seen(slots, end);
    const auto anchor = [](const Lines& text, std::size_t at) {
        // The views partition a contiguous snapshot, including the LFs.
        const char* first = text[at].data();
        const std::string_view last = text[at + context - 1];
        return std::string_view(first, last.data() + last.size());
    };
    const auto bucket = [](std::string_view line) {
        std::size_t hash = 2166136261u;
        for (const unsigned char c : line)
            hash = (hash ^ c) * 16777619u;
        return hash % slots;
    };
    while (end.a - p.a >= context || end.b - p.b >= context) {
        if (end.a - p.a >= context) {
            const auto key = anchor(a, p.a);
            Point& slot = seen[bucket(key)];
            if (slot.b < end.b && anchor(b, slot.b) == key)
                return {p.a, slot.b};
            slot.a = p.a;
            ++p.a;
        }
        if (end.b - p.b >= context) {
            const auto key = anchor(b, p.b);
            Point& slot = seen[bucket(key)];
            if (slot.a < end.a && anchor(a, slot.a) == key)
                return {slot.a, p.b};
            slot.b = p.b;
            ++p.b;
        }
    }
    return end;
}

Path
advance(const Lines& a, const Lines& b, Point begin, Point end, std::vector<Run>& trace) {
    constexpr std::size_t window = 256;
    std::array<Path, window + 1> frontier{};
    frontier[0].at = begin;
    trace.clear();
    Path best{begin};
    for (std::size_t edits = 1; edits <= window; ++edits) {
        // Descending order keeps the previous wave's two predecessors
        // available: k is the number of deletions, edits-k the insertions.
        for (std::size_t k = edits + 1; k-- > 0;) {
            const bool insert = k < edits && frontier[k].at.b < end.b;
            const bool erase = k && frontier[k - 1].at.a < end.a;
            if (!insert && !erase) {
                frontier[k] = {end}; // unreachable: neither successor can advance
                continue;
            }
            Path& path = frontier[k];
            if (erase && (!insert || frontier[k - 1].at.a >= path.at.a)) {
                path = frontier[k - 1];
                ++path.at.a;
            } else {
                ++path.at.b;
            }
            const Point start = path.at;
            while (path.at.a < end.a && path.at.b < end.b && a[path.at.a] == b[path.at.b]) {
                ++path.at.a;
                ++path.at.b;
            }
            if (start != path.at) {
                trace.push_back({{start, path.at}, path.last});
                path.last = trace.size();
            }
            if (path.at == end)
                return path;
            // For a large change, commit the path with the most matches
            // and continue from there rather than retaining quadratic state.
            if (edits == window && path.at.a + path.at.b > best.at.a + best.at.b)
                best = path;
        }
    }
    for (std::size_t id = best.last; id; id = trace[id - 1].previous) {
        const Range& run = trace[id - 1].equal;
        if (run.end.a - run.begin.a >= context)
            return best;
    }
    return {rejoin(a, b, begin, end)};
}

std::vector<Range>
changes(const Lines& a, const Lines& b) {
    Point start{};
    Point end{a.size(), b.size()};
    while (end.a && end.b && a[end.a - 1] == b[end.b - 1]) {
        --end.a;
        --end.b;
    }
    std::vector<Range> result;
    std::vector<Run> trace;
    Point pending = start;
    while (start.a < end.a && start.b < end.b) {
        if (a[start.a] == b[start.b]) {
            if (pending != start)
                result.push_back({pending, start});
            ++start.a;
            ++start.b;
            pending = start;
            continue;
        }
        const Path path = advance(a, b, start, end, trace);
        const std::size_t first = result.size();
        for (std::size_t id = path.last; id; id = trace[id - 1].previous) {
            const Run& run = trace[id - 1];
            const Point from = run.previous ? trace[run.previous - 1].equal.end : pending;
            result.push_back({from, run.equal.begin});
        }
        std::reverse(result.begin() + first, result.end());
        if (path.last)
            pending = trace[path.last - 1].equal.end;
        start = path.at;
    }
    if (pending != end)
        result.push_back({pending, end});
    return result;
}

std::string
quote(std::string_view prefix, std::string_view canonical_path) {
    std::string path(prefix);
    path += canonical_path;
    // Git accepts C-style octal escapes for arbitrary path bytes.
    const auto escape = [](unsigned char c) { return c < 32 || c >= 127 || c == '"' || c == '\\'; };
    if (!path.contains(' ') && !std::ranges::any_of(path, escape))
        return path;
    std::string quoted = "\"";
    for (unsigned char c : path) {
        if (!escape(c)) {
            quoted += static_cast<char>(c);
            continue;
        }
        quoted += '\\';
        for (int shift : {6, 3, 0})
            quoted += static_cast<char>('0' + ((c >> shift) & 7));
    }
    return quoted + '"';
}

std::string
range(std::size_t start, std::size_t stop) {
    const std::size_t count = stop - start;
    return std::to_string(start + (count != 0)) + (count == 1 ? "" : "," + std::to_string(count));
}

void
emit(std::ostream& out, char op, const Lines& text, std::size_t start, std::size_t stop) {
    for (std::size_t i = start; i < stop; ++i) {
        out << op << text[i];
        if (!text[i].ends_with('\n'))
            out << "\n\\ No newline at end of file\n";
    }
}

} // namespace

void
write_patch(std::ostream& out, const FileChange& change, std::string_view canonical_path) {
    if (!change.created && change.original == change.replacement)
        return;
    const std::string old_name = quote("a/", canonical_path);
    const std::string new_name = quote("b/", canonical_path);
    out << "diff --git " << old_name << ' ' << new_name << '\n';
    if (change.created) {
        out << "new file mode 100644\n";
        if (change.replacement.empty())
            return;
    }
    out << "--- " << (change.created ? "/dev/null" : old_name) << "\n+++ " << new_name << '\n';
    const Lines a = lines(change.original);
    const Lines b = lines(change.replacement);
    const std::vector<Range> edits = changes(a, b);
    for (std::size_t i = 0; i < edits.size();) {
        const Point start = edits[i].begin;
        std::size_t last = i;
        while (last + 1 < edits.size()
               && edits[last + 1].begin.a - edits[last].end.a <= 2 * context)
            ++last;
        const Point stop = edits[last].end;
        const std::size_t head = std::min(context, start.a);
        const std::size_t tail = std::min(context, a.size() - stop.a);
        out
            << "@@ -"
            << range(start.a - head, stop.a + tail)
            << " +"
            << range(start.b - head, stop.b + tail)
            << " @@\n";
        std::size_t cursor = start.a - head;
        for (; i <= last; ++i) {
            const Range& edit = edits[i];
            emit(out, ' ', a, cursor, edit.begin.a);
            emit(out, '-', a, edit.begin.a, edit.end.a);
            emit(out, '+', b, edit.begin.b, edit.end.b);
            cursor = edit.end.a;
        }
        emit(out, ' ', a, cursor, stop.a + tail);
    }
}

} // namespace proofline::application::source
