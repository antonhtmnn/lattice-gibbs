from pathlib import Path
import json
import subprocess
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "gibbs_bench"
RAW_DIR = ROOT / "results" / "raw"
PROC_DIR = ROOT / "results" / "processed"
FIGS_DIR = ROOT / "results" / "figs"

for d in (RAW_DIR, PROC_DIR, FIGS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def write_data_file(B: np.ndarray, c: np.ndarray, x0: np.ndarray, path: Path):
    """Stores B, c, x0 in text format, as expected by benchmark_main.cpp."""
    m, n = B.shape
    assert c.shape == (m,)
    assert x0.shape == (m,)

    with path.open("w") as f:
        # B (row-major)
        for i in range(m):
            for j in range(n):
                f.write(f"{B[i, j]:.17g} ")
            f.write("\n")
        f.write("\n")
        # c
        for i in range(m):
            f.write(f"{c[i]:.17g} ")
        f.write("\n\n")
        # x0
        for i in range(m):
            f.write(f"{x0[i]:.17g} ")
        f.write("\n")


def run_single_benchmark(
    sampler: str,
    B: np.ndarray,
    c: np.ndarray,
    x0: np.ndarray,
    *,
    sigma: float,
    r: int,
    tail_B: int,
    tau: int,
    num_samples: int,
    num_chains: int = 1,
    scan: str = "uniform",
    thinning: int = 1,
    gpu_rng: str | None = None,
    seed: int,
    tag: str = "",
    collect_samples: bool = False,
) -> dict:
    """
    Run the benchmark for a given sampler and configuration and return the JSON as dict.

    collect_samples: if True, the C++ binary 'gibbs_bench' writes samples to a file which is
                     loaded into a NumPy array and returned as res["samples"].
    """
    m, n = B.shape
    data_file = RAW_DIR / f"data_m{m}_n{n}_{sampler}_seed{seed}{('_'+tag) if tag else ''}.txt"
    write_data_file(B, c, x0, data_file)

    samples_file = None
    if collect_samples:
        samples_file = RAW_DIR / f"samples_m{m}_n{n}_{sampler}_seed{seed}{('_'+tag) if tag else ''}.txt"

    cmd = [
        str(BINARY),
        sampler,
        str(m), str(n),
        f"{sigma:.17g}",
        str(r),
        str(tail_B),
        str(tau),
        str(num_samples),
        str(num_chains),
        scan,
    ]

    if gpu_rng is not None:
        cmd.append(gpu_rng)

    cmd += [str(thinning), str(seed), str(data_file)]

    if samples_file is not None:
        cmd.append(str(samples_file))

    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
    )
    out = completed.stdout.strip()
    res = json.loads(out)
    res["tag"] = tag

    if collect_samples and samples_file is not None:
        # Each row is one state of length m.
        samples_flat = np.loadtxt(samples_file)
        if samples_flat.ndim == 1:
            # Single sample -> shape (m,) -> add axis
            samples_flat = samples_flat[None, :]
        # reshape to (num_chains, num_samples, m)
        num_chains_ = res.get("num_chains", num_chains)
        num_samples_ = res.get("num_samples", num_samples)
        samples = samples_flat.reshape(num_chains_, num_samples_, m)
        res["samples"] = samples
        res["samples_file"] = str(samples_file)
    else:
        res["samples"] = None
        res["samples_file"] = None

    return res
