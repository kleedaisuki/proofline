import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def measure(build: Path, op: str, ranks: int, start: int) -> list[dict]:
    binary = "alltoall" if op == "all_to_all" else op
    with TemporaryDirectory() as tmp:
        report = Path(tmp) / "results.json"
        flags = f"-t {ranks} -g 1 -b {start} -e 1G -f 2 -d float -w 5 -n 20 -N 3 -a 3 -c 1"
        subprocess.run(
            [build / f"{binary}_perf", *flags.split(), "-J", report],
            stdout=sys.stderr,
            check=True,
        )
        data = json.loads(report.read_text())
    if data["out_of_bounds"]["count"]:
        raise ValueError(f"invalid {ranks}-GPU {op} run")
    return data["results"]


def summarize(results: list[dict], start: int):
    exponents = range(start.bit_length() - 1, 31)
    stride = len(exponents)
    if len(results) != 3 * stride:
        raise ValueError("incomplete sweep")
    for i, exponent in enumerate(exponents):
        size = 1 << exponent
        runs = []
        for j in range(i, len(results), stride):
            row = results[j]
            run = row["out_of_place"]
            if row["size"] != size or run["nwrong"] != 0:
                raise ValueError(f"invalid result at {size} bytes")
            runs.append(run)
        runs.sort(key=lambda run: run["time"])
        low, mid, high = runs
        yield size, mid["time"], mid["alg_bw"], mid["bus_bw"], low["time"], high["time"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("ranks", type=int, nargs="+", choices=(2, 4, 8))
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["ranks", "op", "bytes", "time_us", "algbw_GBs", "busbw_GBs", "min_us", "max_us"]
    )
    for ranks in args.ranks:
        for op in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
            start = 8 if op == "all_reduce" else 16 * ranks
            results = measure(args.build, op, ranks, start)
            writer.writerows((ranks, op, *row) for row in summarize(results, start))


if __name__ == "__main__":
    main()
