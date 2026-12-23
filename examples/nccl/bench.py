"""Reproduce b200.csv on one node with NVIDIA/nccl-tests at
2aba2b06a8a90ef2d2c57daf5672c37889182b9c:

    make -C nccl-tests -j4 NVCC_GENCODE='-gencode=arch=compute_100,code=sm_100'
    python bench.py nccl-tests/build 2 > results.csv

Modal B200, driver 620.70.10, CUDA 12.9.1, NCCL 2.27.3. NCCL reported 18
NVLinks per participating GPU. The low all-reduce bandwidth is an observation
on this host, not a link rating. No algorithm or protocol was forced.

Out-of-place only. Each cycle reports the slowest rank's mean over 20 iterations.
Time and decimal GB/s come from the median-time cycle. Bytes are nccl-tests size.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def measure(build: Path, op: str, ranks: int) -> list[dict]:
    # Partitioned collectives round each rank's chunk down to 16 bytes.
    start = 8 if op == "all_reduce" else 16 * ranks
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
    results = data["results"]
    sizes = [1 << i for i in range(start.bit_length() - 1, 31)]
    if data["out_of_bounds"]["count"] or [row["size"] for row in results] != sizes * 3:
        raise ValueError(f"invalid {ranks}-GPU {op} run")
    return results


def summarize(results: list[dict]):
    samples = {}
    for row in results:
        run = row["out_of_place"]
        if run["nwrong"] != 0:
            raise ValueError(f"incorrect result at {row['size']} bytes")
        samples.setdefault(row["size"], []).append(run)
    for size, runs in samples.items():
        low, mid, high = sorted(runs, key=lambda run: run["time"])
        yield size, mid["time"], mid["alg_bw"], mid["bus_bw"], low["time"], high["time"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("ranks", type=int, nargs="+", choices=(2, 4, 8))
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["ranks", "op", "bytes", "time_us", "algbw_GBs", "busbw_GBs", "min_us", "max_us"]
    )
    for ranks in args.ranks:
        for op in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
            for row in summarize(measure(args.build, op, ranks)):
                writer.writerow((ranks, op, *row))


if __name__ == "__main__":
    main()
