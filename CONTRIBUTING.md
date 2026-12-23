# Contributing to Proofline

Thanks for helping improve Proofline!

## Local Development Setup

```bash
git clone https://github.com/kongtou20070406/proofline.git
cd proofline
python -m pip install "scikit-build-core>=0.11" "pybind11>=3" ninja
python -m pip install --no-build-isolation -e ".[dev]"
```

Build with Python 3.10+, CMake 3.23+ and a C++23 compiler. Keep one activated
environment per Python ABI. Python edits are visible in a new interpreter.
After a C++ edit, run `python -m pip install --no-build-isolation --no-deps -e .`
in the same environment. This refreshes the installed extension using the
existing wheel-tag build tree. Restart processes which already loaded it.
See [incremental builds](docs/architecture.md#incremental-native-development)
for the equivalent uv workflow and the CMake-only loop.

Use the [domain map](docs/domain-map.md) to find the owner of a decision. Keep workload
facts and tunable policy in [configuration data](proofline/config/data), rules
and selection in the owning [native context](cpp/include/proofline), and
framework objects, source editing and presentation in the host.
See the [architecture guide](docs/architecture.md) for worked examples.

To add a native use case, declare its types in
`cpp/include/proofline/<context>/<name>.hpp`, implement the operation in
`cpp/src/<context>/<name>.cpp`, and exercise it in `cpp/tests/<context>/<name>.cpp`.
Register it once with `proofline_service(<context> <name>)` in the context's
`components.cmake`. A host-facing operation supplies
`cpp/python/<context>/<name>.cpp` and `proofline/_native/<name>.pyi`.
The [binding registry](tools/native_registry.py) derives activation order
from the stubs. Use `NO_BINDING` for a native-only service. Keep existing
installed header paths stable when moving implementation files.

Run the C++ tests independently with CMake 3.23+ and Ninja, then the Python journeys:

```bash
cmake --preset kernel
cmake --build --preset kernel
ctest --preset kernel
python -m pytest -p no:cacheprovider tests
```

Public Python names live in [the export map](proofline/_api.py). Importing a domain
loads its handlers on demand. After changing the map or the native modules, run
`python tools/api_stubs.py` to refresh IDE declarations. The installed package ships
the declarations; the generator runs only during development.

For clangd, activate the development environment and run `cmake --preset dev`
followed by `cmake --build --preset dev-extension`. This builds only the
extension and its prerequisites. Use `cmake --build --preset dev` when you
also need all native tests. Both presets share the same build tree.
The checked-in [clangd configuration](.clangd) reads the generated
`build/dev/compile_commands.json`. The build also supplies the generated
catalogs and binding registry referenced by the translation units.

## Optional: Verifying Lean 4 Proofs Locally

Install [Lean 4](https://leanprover.github.io/) (`v4.34.1` or newer `Std`-compatible toolchain) and ensure `lean` is on your `PATH` (or set `PROOFLINE_LEAN_BIN=/path/to/lean`):

```bash
lean -DwarningAsError=true proofs/PerfRulerBounds.lean
lean -DwarningAsError=true proofs/examples/RecurrentWM_RTX5090_Cert.lean
```

## Calibration Profiles & New Hardware Presets

To benchmark, export, and validate a measured hardware profile on your own GPU or Apple Silicon machine (peak `bf16`/`fp16`/`fp32`/`sfu` FLOP/s, memory bandwidth, eager dispatch latency, and graph/command-buffer step floor):

```bash
python -m proofline.measure_machine --out profiles/your-device.json
python -m proofline.calibrate --inspect profiles/your-device.json
```

Pass the resulting JSON directly via `--gpu profiles/your-device.json`. To add a
named machine, extend the [device catalog](proofline/config/data/devices.json) or
write a local [configuration overlay](docs/hardware.md). Keep public measured profiles
in `profiles/` and their bundled copies in `proofline/profiles/` identical.
Run `proofline config validate` and check the effective values with
`proofline config show --catalog devices --entry NAME`.

## Documentation & Test Invariants

- Both [`README.md`](README.md) and [`README.zh-CN.md`](README.zh-CN.md) are covered by [`tests/test_readme_links.py`](tests/test_readme_links.py): every relative link must resolve and both READMEs must mirror top-level section structure.
- Core bounds changes must keep caller models unmutated (same device, same dtype, identical weights before and after `analyze()`).
