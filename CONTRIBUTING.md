# Contributing to Proofline

Thanks for helping improve Proofline!

## Local Development Setup

```bash
git clone https://github.com/kleedaisuki/proofline.git
cd proofline
python -m pip install -e ".[dev]"
```

Build with Python 3.10+ and a C++23 compiler. The editable install links Python to
the checkout. Reinstall after changing C++ or pybind11 sources. Keep policies in
[configuration data](proofline/config/data), I/O and selection in Python and
reusable calculations in the [kernel](cpp/include/proofline).
See the [architecture guide](docs/architecture.md) for a map of these boundaries.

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
