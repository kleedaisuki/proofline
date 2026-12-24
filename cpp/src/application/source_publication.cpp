#include "proofline/application/source_publication.hpp"
#include "source_patch.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>

namespace proofline::application::source {
namespace fs = std::filesystem;

namespace {

using Changes = std::map<std::string, const FileChange*, std::less<>>;

std::string
utf8(const fs::path& path) {
    const std::u8string name = path.generic_u8string();
    return {reinterpret_cast<const char*>(name.data()), name.size()};
}

fs::path
from_utf8(std::string_view name) {
    return std::u8string_view(reinterpret_cast<const char8_t*>(name.data()), name.size());
}

bool
within(const fs::path& path, const fs::path& directory) {
    if (path.empty() || directory.empty())
        return false;
    return std::mismatch(directory.begin(), directory.end(), path.begin(), path.end()).first
           == directory.end();
}

bool
overlaps(const fs::path& file, const fs::path& other) {
    return within(file, other) || within(other, file);
}

fs::path
destination(const fs::path& path) {
    if (path.empty())
        return {};
    auto absolute = fs::absolute(path);
    if (!absolute.has_filename())
        absolute = absolute.parent_path();
    if (absolute.filename() == "." || absolute.filename() == "..")
        return fs::weakly_canonical(absolute);
    // Resolve parent links but keep the final directory entry itself. The
    // publication must not follow an existing destination link into a checkout.
    return fs::weakly_canonical(absolute.parent_path()) / absolute.filename();
}

// Files generated alongside the sources may be refreshed in place. In
// particular, -o can point at last run's JSON, even when the import root
// contains that report. A model configuration is also JSON, but belongs to
// the application and must be copied into the published tree.
bool
previous_artifact(const fs::path& file, bool patch) {
    const auto kind = fs::symlink_status(file);
    if (!fs::exists(kind))
        return true;
    if (!fs::is_regular_file(kind) || file.extension() == ".py")
        return false;
    std::ifstream input(file, std::ios::binary);
    std::array<char, 256> bytes;
    input.read(bytes.data(), bytes.size());
    if (input.bad() || !input.is_open())
        return false;
    std::string_view header(bytes.data(), static_cast<std::size_t>(input.gcount()));
    if (header.empty())
        return true;
    if (patch)
        return header.starts_with("diff --git ");
    if (header.starts_with("\xef\xbb\xbf"))
        header.remove_prefix(3);
    // Identify the leading schema field written by the source serializer,
    // rather than a mention of Proofline somewhere in a model's JSON data.
    const auto consume = [&](std::string_view token) {
        header.remove_prefix(std::min(header.size(), header.find_first_not_of(" \t\r\n")));
        if (!header.starts_with(token))
            return false;
        header.remove_prefix(token.size());
        return true;
    };
    if (consume("{"))
        return consume("\"schema\"") && consume(":") && consume("\"proofline.source.");
    // A caller can reserve a JSON report with a plain-text placeholder,
    // while JSON arrays and scalar values are legitimate application assets.
    return file.extension() == ".json"
           && !header.contains('\0')
           && (header.empty() || !std::string_view("[\"-0123456789").contains(header.front()))
           && !header.starts_with("true")
           && !header.starts_with("false")
           && !header.starts_with("null");
}

// Inspect the exact staged tree: asset paths arise during copying and a
// generated companion has no entry in the checkout yet. An absent leaf may
// still lie under an exported file or symlink, never a writable directory.
void
reserve_nested(const fs::path& tree, const fs::path& folder, const fs::path& artifact) {
    if (!within(artifact, folder))
        return;
    const auto staged = tree / artifact.lexically_relative(folder);
    auto current = tree;
    for (const auto& component : artifact.lexically_relative(folder)) {
        current /= component;
        const auto kind = fs::symlink_status(current);
        if (!fs::exists(kind))
            return;
        if (!fs::is_directory(kind) || current == staged)
            throw std::invalid_argument(
                "Artifact overlaps the exported project: " + utf8(artifact)
            );
    }
}

bool
matches(const fs::path& file, std::string_view bytes) {
    if (!fs::is_regular_file(file) || fs::file_size(file) != bytes.size())
        return false;
    std::ifstream input(file, std::ios::binary);
    std::array<char, 65536> block;
    if (!input)
        throw std::runtime_error("Cannot read source " + utf8(file));
    while (!bytes.empty()) {
        const auto size = std::min(bytes.size(), block.size());
        if (!input.read(block.data(), static_cast<std::streamsize>(size))
            || bytes.substr(0, size) != std::string_view(block.data(), size))
            return false;
        bytes.remove_prefix(size);
    }
    return true;
}

Changes
prepare(
    const fs::path& root,
    std::span<const FileChange> changes,
    const fs::path& output,
    const std::set<fs::path>& reserved
) {
    Changes edits;
    for (const FileChange& change : changes) {
        const fs::path relative = from_utf8(change.path);
        const fs::path file = fs::weakly_canonical(root / relative);
        if (relative.has_root_path()
            || !relative.has_filename()
            || !within(file, root)
            || file == root
            || within(file, output)
            || std::ranges::any_of(reserved, [&](const fs::path& destination) {
                   return overlaps(file, destination);
               }))
            throw std::invalid_argument("Expected a project source path: " + change.path);
        if (change.created) {
            if (fs::exists(fs::symlink_status(file))) {
                if (matches(file, change.replacement))
                    continue;
                throw std::invalid_argument("Generated file conflicts with " + change.path);
            }
        } else {
            if (!matches(file, change.original))
                throw std::invalid_argument("Source changed during compilation: " + change.path);
            if (change.original == change.replacement)
                continue;
        }
        // The same file can appear under two import names through a symlink.
        // Patch its real project entry once, keeping the symlink a symlink.
        const std::string name = utf8(file.lexically_relative(root));
        const auto [it, inserted] = edits.emplace(name, &change);
        if (!inserted && it->second->replacement != change.replacement)
            throw std::invalid_argument("Conflicting source edits for " + name);
    }
    return edits;
}

bool
cache(const fs::path& path) {
    static const std::set<fs::path> names{
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        ".tox",
        ".temp",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "__pycache__",
        "node_modules"
    };
    return names.contains(path.filename())
           || path.filename().generic_u8string().starts_with(u8".proofline-source-")
           || path.extension() == ".pyc"
           || path.extension() == ".pyo";
}

std::vector<fs::path>
retired_companions(const fs::path& target, const fs::path& staged) {
    std::vector<fs::path> result;
    if (!fs::is_directory(fs::symlink_status(target)))
        return result;
    // The exported project has no extra manifest. A switch of backend can
    // retire a kernel module, but hand-written files remain the user's own.
    for (auto it = fs::recursive_directory_iterator(target);
         it != fs::recursive_directory_iterator();
         ++it) {
        const auto& path = it->path();
        if (cache(path)) {
            it.disable_recursion_pending();
            continue;
        }
        if (path.extension() != ".py" || !fs::is_regular_file(it->symlink_status()))
            continue;
        const auto relative = path.lexically_relative(target);
        if (fs::exists(fs::symlink_status(staged / relative)))
            continue;
        std::array<char, kernel_companion_header.size()> prefix;
        std::ifstream in(path, std::ios::binary);
        if (in.read(prefix.data(), prefix.size())
            && std::string_view(prefix.data(), prefix.size()) == kernel_companion_header)
            result.push_back(relative);
    }
    return result;
}

// Each staging directory is adjacent to its destination, including when a
// checkout and a patch are on separate volumes. A fresh export needs just
// one directory rename. Refreshing a tree replaces only projected entries.
class PublicationBatch {
    struct Move {
        fs::path from, to;
    };

    std::vector<fs::path> work_;
    std::vector<Move> moves_;

    void
    move(const fs::path& from, const fs::path& to) {
        moves_.push_back({from, to});
        std::error_code error;
        fs::rename(from, to, error);
        if (error) {
            moves_.pop_back();
            throw fs::filesystem_error("Cannot install source artifact", from, to, error);
        }
    }

public:
    ~PublicationBatch() {
        std::error_code error;
        bool recovered = true;
        for (auto it = moves_.rbegin(); it != moves_.rend(); ++it) {
            fs::rename(it->to, it->from, error);
            recovered &= !error;
        }
        if (recovered)
            for (const fs::path& path : work_)
                fs::remove_all(path, error);
    }

    fs::path
    stage(const fs::path& target) {
        fs::create_directories(target.parent_path());
        std::random_device random;
        for (;;) {
            const auto folder =
                target.parent_path() / (".proofline-source-" + std::to_string(random()));
            if (fs::create_directory(folder)) {
                work_.push_back(folder);
                return folder / "new";
            }
        }
    }

    void
    install(const fs::path& staged, const fs::path& target, const fs::path& backup) {
        const auto current = fs::symlink_status(target);
        if (!fs::exists(current)) {
            move(staged, target);
            return;
        }
        const bool directory = fs::is_directory(fs::symlink_status(staged));
        if (directory != fs::is_directory(current))
            throw std::invalid_argument("Source artifact path collision: " + utf8(target));
        if (!directory) {
            move(target, backup);
            move(staged, target);
            return;
        }
        fs::create_directory(backup);
        // CPython timestamp caches can alias a same-size edit within one
        // second. Retire the old cache alongside the replaced modules.
        if (fs::exists(fs::symlink_status(target / "__pycache__")))
            move(target / "__pycache__", backup / "__pycache__");
        std::vector<fs::path> children;
        for (const auto& entry : fs::directory_iterator(staged))
            children.push_back(entry.path().filename());
        for (const auto& child : children)
            install(staged / child, target / child, backup / child);
    }

    void
    install_project(const fs::path& staged, const fs::path& target) {
        const fs::path backup = staged.parent_path() / "old";
        for (const auto& relative : retired_companions(target, staged)) {
            fs::create_directories((backup / relative).parent_path());
            move(target / relative, backup / relative);
        }
        install(staged, target, backup);
    }

    void
    commit() {
        moves_.clear();
    }
};

void
write(const fs::path& path, const auto& emit) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    emit(out);
    out.close();
    if (!out)
        throw std::runtime_error("Cannot write source artifact: " + utf8(path));
}

void
copy_link(const fs::path& root, const fs::path& path, const fs::path& target) {
    const auto link = fs::read_symlink(path);
    if (!link.is_absolute() || !within(link.lexically_normal(), root)) {
        fs::copy_symlink(path, target);
        return;
    }
    // An absolute link to an edited module must resolve to the exported
    // revision, even if the user later moves the output to another machine.
    const auto relative = link.lexically_normal().lexically_relative(path.parent_path());
    if (fs::is_directory(path))
        fs::create_directory_symlink(relative, target);
    else
        fs::create_symlink(relative, target);
}

std::size_t
snapshot(
    const fs::path& root,
    const fs::path& tree,
    const Changes& edits,
    const std::set<fs::path>& excluded
) {
    fs::create_directory(tree);
    std::size_t copied = 0;
    for (auto it = fs::recursive_directory_iterator(root); it != fs::recursive_directory_iterator();
         ++it) {
        const auto& path = it->path();
        if (excluded.contains(path) || cache(path)) {
            it.disable_recursion_pending();
            continue;
        }
        const fs::path relative = path.lexically_relative(root);
        const fs::path target = tree / relative;
        const auto kind = it->symlink_status();
        if (fs::is_directory(kind)) {
            if (fs::is_empty(path))
                fs::create_directories(target);
            continue;
        }
        if (edits.contains(utf8(relative)))
            continue;
        if (fs::is_symlink(kind)) {
            fs::create_directories(target.parent_path());
            copy_link(root, path, target);
        } else if (fs::is_regular_file(kind)) {
            fs::create_directories(target.parent_path());
            fs::copy_file(path, target);
        } else {
            continue; // Sockets and pipes belong to the running process.
        }
        ++copied;
    }
    for (const auto& [name, change] : edits) {
        const auto relative = from_utf8(name);
        const auto target = tree / relative;
        write(target, [&](std::ostream& out) { out << change->replacement; });
        if (!change->created)
            fs::permissions(target, fs::status(root / relative).permissions());
    }
    return copied;
}

} // namespace

Publication
publish(
    const fs::path& project_root,
    std::span<const FileChange> changes,
    const fs::path& output,
    const fs::path& patch,
    std::span<const fs::path> reports
) {
    const fs::path root = fs::canonical(project_root);
    const fs::path folder = destination(output);
    if (folder.empty() && patch.empty())
        throw std::invalid_argument("Expected an output project or patch path");
    if (!fs::is_directory(root) || within(root, folder))
        throw std::invalid_argument("Separate the source, project and patch destinations");
    std::set<fs::path> artifacts;
    const auto reserve = [&](const fs::path& path, bool is_patch) -> fs::path {
        if (path.empty())
            return {};
        const auto file = destination(path);
        if (within(folder, file)
            || within(root, file)
            || std::ranges::any_of(artifacts, [&](const fs::path& other) {
                   return overlaps(file, other);
               }))
            throw std::invalid_argument(
                "Use separate paths for the JSON report and source artifacts"
            );
        if (!output.empty()
            && !within(file, folder)
            && within(
                fs::absolute(path).lexically_normal(),
                fs::absolute(output).lexically_normal()
            ))
            throw std::invalid_argument("Artifact escapes the exported project: " + utf8(path));
        if (within(file, root) && !within(file, folder) && !previous_artifact(file, is_patch))
            throw std::invalid_argument("Artifact would replace a project file: " + utf8(file));
        if (fs::is_directory(fs::symlink_status(file)))
            throw std::invalid_argument("Expected a file destination: " + utf8(file));
        artifacts.insert(file);
        return file;
    };
    const fs::path diff = reserve(patch, true);
    for (const auto& report : reports)
        reserve(report, false);
    const Changes edits = prepare(root, changes, folder, artifacts);
    Publication result;
    for (const auto& [name, change] : edits)
        result.files.push_back(name);

    PublicationBatch batch;
    fs::path tree;
    if (!folder.empty()) {
        tree = batch.stage(folder);
        auto skip = artifacts;
        skip.insert(folder);
        skip.insert(tree.parent_path());
        result.copied = snapshot(root, tree, edits, skip);
        for (const auto& file : artifacts)
            reserve_nested(tree, folder, file);
    }
    if (!diff.empty()) {
        const bool nested = within(diff, folder);
        const fs::path staged = nested ? tree / diff.lexically_relative(folder) : batch.stage(diff);
        write(staged, [&](std::ostream& out) {
            for (const auto& [name, edit] : edits)
                write_patch(out, *edit, name);
        });
        if (!nested)
            batch.install(staged, diff, staged.parent_path() / "old");
    }
    if (!folder.empty())
        batch.install_project(tree, folder);
    batch.commit();
    return result;
}

} // namespace proofline::application::source
