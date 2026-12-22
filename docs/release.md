# Building and checking native distributions

The Python package and its C++23 kernel ship as a single binary wheel. A source
distribution (sdist) is also published for consumers with their own toolchain.
The [CI workflow](../.github/workflows/ci.yml) checks three different installation
paths: standalone CMake/CTest, Python editable installs with CPU PyTorch, and a
wheel built from the sdist in an isolated environment.

## Reproduce the packaging check

This fork distributes its binaries on [GitHub Releases](https://github.com/kleedaisuki/proofline/releases).
The [PyPI distribution named proofline](https://pypi.org/project/proofline/)
belongs to a different project. Use the versioned GitHub install command
in the [quickstart](../README.md#native-engine-and-editable-workloads).

Run from the checkout using Python 3.13 and a C++23 compiler. Use a fresh output
directory so that each glob selects just the artifact built in this invocation.

```bash
python -m pip install build twine
python -m build --outdir .temp/package-check/dist
python -m twine check --strict .temp/package-check/dist/*
python -m venv .temp/package-check/installed
.temp/package-check/installed/bin/python -m pip install --no-deps .temp/package-check/dist/*.whl
.temp/package-check/installed/bin/python -I tests/packaging/check_wheel.py
```

By default [build](https://build.pypa.io/en/stable/how-to/basic-usage.html)
creates an sdist and builds the wheel from its contents. The
[installation check](../tests/packaging/check_wheel.py) checks C++ bindings
against their type stubs, compares all packaged policy and schema files, validates
the configuration, solves a TOML resource graph and renders an HTML
serving report. The CLI runs outside the checkout; the check compares its
packaged JavaScript and CSS with the source distribution. The deliberately
minimal install exercises the torch-free serving path, reads a pinned native
resource revision and generates both Triton and CUDA dispatch modules from
the typed kernel IR. The installation check compiles the generated Python
syntax; device execution is covered separately by the
[backend journeys](../tests/specialization). Python 3.10 also needs
`tomli`. For normal use, install the wheel with its declared dependencies.

## Release matrix and promotion

As of 2026-12-22, [publish.yml](../.github/workflows/publish.yml) uses
[cibuildwheel 4.4.0](https://github.com/pypa/cibuildwheel/releases/tag/v4.4.0)
on native runners to build, repair, install and check each wheel from **the same
verified sdist**. The interpreter versions are ordinary CPython builds:

| Platform | CPUs | Versions |
|---|---|---|
| manylinux 2.28 | x86-64, aarch64 | 3.10–3.15 |
| macOS 14+ | arm64 | 3.10–3.15 |
| macOS 14+ | x86-64 | 3.10–3.12 |
| Windows | x86-64 | 3.10–3.15 |

The matrix follows [PyTorch wheel availability](https://pypi.org/project/torch/2.2.2/#files)
for Intel Macs. When adding an interpreter, check the declared dependencies as
well as the [wheel build identifiers](https://cibuildwheel.pypa.io/en/stable/options/#build-skip).
Update the matrix and its matching installation smoke test together.

**Windows source builds of the v2.3.0 tag.** Use the Windows wheel or
clang-cl 22 from the Visual Studio 2026 LLVM tools with Ninja. On 2026-12-22
the [Windows comparison](https://github.com/kleedaisuki/proofline/actions/runs/51106231883/job/157814269094)
found that MSVC 19.52 kept the lengths of the nested constant initializer
lists but zeroed their fields, breaking all 38 built-in devices. With
[named arrays](../cpp/src/infrastructure/catalog.cmake) and read-only spans,
MSVC produced the same 38 physical revisions as clang-cl 22.1.3 on the
original tag. This fix is in the subsequent checkout; the tagged source
archive stays byte-for-byte identical. The installed-wheel check compares
the native records with the packaged JSON on every platform.

1. Choose a tag matching `v<project.version>`. A manual run on that tag with
   `publish_to_pypi` unset produces the `python-package-distributions` artifact
   for inspection. Its contents are the sdist and repaired wheels.
2. The GitHub Release event adds missing distributions. A tester may already
   have installed an attached wheel, so keep its bytes stable for that tag.
3. Only a manual run with `publish_to_pypi` enabled invokes the separate
   [trusted publisher](https://docs.pypi.org/trusted-publishers/using-a-publisher/)
   job. The repository, workflow, `pypi` environment and project name must match
   the trusted publisher registered by the package owner.

## Performance regression action

Use the [composite action](../.github/actions/proofline-gate/action.yml) in a
checkout after installing Proofline. Pass an optional `config` path to apply the
same overlay to both targets. Explicit `gpu`, PyTorch `dtype` and LLM `quant`
inputs take precedence over command defaults. The action compares single-device estimates, writes
`proofline_diff.md` and copies it into the job summary even on a failed gate.
