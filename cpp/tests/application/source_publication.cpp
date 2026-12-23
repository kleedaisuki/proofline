#include "proofline/application/source_publication.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace proofline::application::source;

namespace {

void
put(const fs::path& path, std::string_view text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << text;
    out.close();
    assert(out);
}

std::string
read(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    assert(in);
    return {std::istreambuf_iterator<char>(in), {}};
}

void
collision(const auto& attempt) {
    try {
        attempt();
    } catch (const std::invalid_argument&) {
        return;
    }
    assert(false);
}

void
bundle(const fs::path& root) {
    const auto model = root / u8"src/模型 1.py";
    const auto output = root / "build" / "optimized";
    const auto patch = root / "build" / "changes.patch";
    const std::array<fs::path, 1> excluded{root / "report.json"};
    const std::string original =
        "# coding: latin-1\r\n# caf\xe9\r\ndef run(x):\r\n    return x + x";
    const std::string edited = "# coding: latin-1\r\n# caf\xe9\r\ndef run(x):\r\n    return x * 2";
    const std::string weights("w\0\xff", 3);
    put(model, original);
    put(root / "src/__init__.py", "");
    put(root / "data.bin", weights);
    put(root / ".git/config", "private checkout state");
    put(root / ".venv/site-packages/other.py", "dependency");
    put(root / "src/__pycache__/stale.pyc", "stale");
    put(root / "report.json", "previous report");
    fs::create_directories(root / "assets");
#ifndef _WIN32
    fs::permissions(model, fs::perms::owner_exec, fs::perm_options::add);
#endif
    std::vector<FileChange> edits{
        {"src/模型 1.py", original, edited},
        {"src/extra.py", "", "VALUE = 1\n", true},
        {"src/__init__.py", "", ""},
        {"src/empty.py", "", "", true}
    };
    const auto first = publish(root, edits, output, patch, excluded);
    assert(
        first.files == std::vector<std::string>({"src/empty.py", "src/extra.py", "src/模型 1.py"})
    );
    assert(first.copied == 2);
    assert(read(model) == original);
    assert(read(output / u8"src/模型 1.py") == edited);
    assert(read(output / "src/empty.py").empty());
    assert(read(output / "src/extra.py") == "VALUE = 1\n");
    assert(read(output / "src/__init__.py").empty());
    assert(read(output / "data.bin") == weights);
    assert(fs::is_directory(output / "assets"));
    assert(fs::status(output / u8"src/模型 1.py").permissions() == fs::status(model).permissions());
    assert(!fs::exists(output / ".venv"));
    assert(!fs::exists(output / ".git"));
    assert(!fs::exists(output / "src/__pycache__"));
    assert(!fs::exists(output / "report.json"));
    const auto diff = read(patch);
    assert(diff.contains("diff --git a/src/extra.py b/src/extra.py\nnew file mode 100644\n"));
    assert(diff.contains(" # caf\xe9\r\n"));
    assert(diff.contains("-    return x + x\n\\ No newline at end of file\n"));
    assert(diff.contains("+    return x * 2\n\\ No newline at end of file\n"));

    put(output / "src/__pycache__/extra.pyc", "old code");
    put(output / "local-note", "keep");
    const auto again = publish(root, edits, output, patch, excluded);
    assert(again.files == first.files && again.copied == first.copied);
    assert(read(patch) == diff);
    assert(!fs::exists(output / "build"));
    assert(!fs::exists(output / "src/__pycache__"));
    assert(read(output / "local-note") == "keep");
    const auto patch_only = publish(root, edits, {}, patch);
    assert(patch_only.copied == 0 && read(patch) == diff);

    // Installation of an external patch precedes overlaying the package.
    // A type collision during overlay must restore the previous pair.
    put(root / "assets/conflict", "regular");
    fs::create_directories(output / "assets/conflict");
    put(output / "src/kernel.py", kernel_companion_header);
    edits[0].replacement = "updated";
    collision([&] { (void)publish(root, edits, output, patch); });
    assert(read(patch) == diff);
    assert(read(output / u8"src/模型 1.py") == edited);
    assert(read(output / "src/kernel.py") == kernel_companion_header);
    assert(fs::is_directory(output / "assets/conflict"));

    put(model, "later revision");
    collision([&] { (void)publish(root, edits, {}, patch); });
    assert(read(patch) == diff);
    assert(read(model) == "later revision");
}

void
layout(const fs::path& root) {
    const auto output = root / "out";
    const auto patch = output / "review" / "changes.patch";
    put(root / "model.py", "x = 0\n");
    const std::vector<FileChange> edits{{"model.py", "x = 0\n", "x = 1\n"}};
    const auto plain = publish(root, {}, output, patch);
    assert(plain.files.empty() && plain.copied == 1 && read(patch).empty());
    const auto result = publish(root, edits, output, patch);
    assert(result.copied == 0 && read(patch).contains("+x = 1"));
    collision([&] { (void)publish(root, edits, output, output / "model.py"); });
    collision([&] { (void)publish(root, edits, {}, root / "model.py"); });
    collision([&] { (void)publish(root, {}, {}, root / "model.py"); });
    collision([&] { (void)publish(root, edits, root, {}); });
    assert(read(root / "model.py") == "x = 0\n");
    assert(read(output / "model.py") == "x = 1\n");

    // Refresh a Triton-style export using a program that needs no sibling.
    const std::string kernel = std::string(kernel_companion_header) + "def run(): pass\n";
    const std::vector<FileChange> compiled{{"model_kernel.py", {}, kernel, true}};
    const auto gpu = publish(root, compiled, output, patch);
    assert(gpu.files.size() == 1 && read(output / "model_kernel.py") == kernel);
    put(output / "user_kernel.py", "# user code\n");
    const auto portable = publish(root, edits, output, patch);
    assert(portable.files == result.files);
    assert(!fs::exists(output / "model_kernel.py"));
    assert(read(output / "user_kernel.py") == "# user code\n");

    std::error_code unavailable;
    fs::create_symlink("model.py", root / "alias.py", unavailable);
    if (!unavailable) {
        fs::create_symlink(root / "model.py", root / "absolute.py");
        const std::vector<FileChange> alias{{"alias.py", "x = 0\n", "x = 2\n"}};
        const auto via_alias = publish(root, alias, output, {});
        assert(via_alias.files == std::vector<std::string>{"model.py"});
        assert(fs::read_symlink(output / "alias.py") == "model.py");
        assert(read(output / "alias.py") == "x = 2\n");
        assert(read(output / "absolute.py") == "x = 2\n");
        assert(read(root / "alias.py") == "x = 0\n");
    }
}

void
report_destinations(const fs::path& root) {
    const auto out = root / "build/out";
    const auto patch = out / "review/changes.patch";
    put(root / "model.py", "x = 0\n");
    put(root / "config.json", R"({"size":16})");
    const std::vector<FileChange> edits{
        {"model.py", "x = 0\n", "x = 1\n"},
        {"helper.py", {}, "x = 42\n", true}
    };
    const auto publish_with = [&](const fs::path& report) {
        return publish(root, edits, out, patch, std::span(&report, 1));
    };
    const auto result = publish_with(out / "review/plan.json");
    assert(result.files.size() == 2 && result.copied == 1);
    assert(read(out / "helper.py") == "x = 42\n");
    const auto before = read(patch);
    for (const auto& artifact :
         {out,
          patch,
          patch.parent_path(),
          patch / "plan.json",
          out / "model.py",
          out / "model.py/plan.json",
          out / "config.json",
          out / "helper.py",
          root / "config.json",
          root / "helper.py"}) {
        collision([&] { (void)publish_with(artifact); });
    }
    collision([&] { (void)publish(root, edits, out, root / "config.json"); });
    assert(read(patch) == before);
    assert(read(root / "config.json") == R"({"size":16})");
    assert(read(out / "config.json") == read(root / "config.json"));
    const auto data = root / "assets.json";
    for (const auto* bytes :
         {"\xef\xbb\xbf{\"dim\":4}",
          "42",
          "false",
          "\"words\"",
          R"({"module":"proofline.source.project"})"}) {
        put(data, bytes);
        collision([&] { (void)publish_with(data); });
    }
    put(data, R"({"schema": "proofline.source.v1"})");
    assert(publish_with(data).copied == 1);
}

void
separated_edits(const fs::path& root) {
    std::string body;
    for (int i = 0; i < 5000; ++i)
        body += "# existing line " + std::to_string(i) + "\n";
    std::string helper;
    for (int i = 0; i < 330; ++i)
        helper += "# generated code " + std::to_string(i) + "\n";
    const FileChange change{"large.py", body + "x = 1\n", helper + body + "x = 2\n"};
    put(root / change.path, change.original);
    const auto patch = root / "large.patch";
    const auto result = publish(root, std::span(&change, 1), {}, patch);
    assert(result.files.size() == 1);
    const std::string diff = read(patch);
    assert(diff.contains("+# generated code 329\n"));
    assert(diff.contains("-x = 1\n+x = 2\n"));
    assert(!diff.contains("existing line 1000"));
}

} // namespace

int
main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto work =
        fs::current_path() / ".temp" / ("source-publication-" + std::to_string(stamp));
    bundle(work / "project");
    layout(work / "second");
    report_destinations(work / "reports");
    separated_edits(work / "large");
    for (const auto& entry : fs::recursive_directory_iterator(work))
        assert(!entry.path().filename().generic_u8string().starts_with(u8".proofline-source-"));
    fs::remove_all(work);
}
