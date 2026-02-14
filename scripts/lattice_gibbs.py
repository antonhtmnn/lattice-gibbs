from pathlib import Path
import json
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build" / "gibbs_cli"

DATA_DIR    = ROOT / "data"
INPUTS_DIR  = DATA_DIR / "inputs"
OUTPUTS_DIR = DATA_DIR / "outputs"
PLOTS_DIR   = DATA_DIR / "plots"

for d in (INPUTS_DIR, OUTPUTS_DIR, PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def write_data_file(B: np.ndarray, c: np.ndarray, x0: np.ndarray, path: Path):
    """Stores B, c, x0 in text format, as expected by gibbs_cli."""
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


def run_gibbs(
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
    Run gibbs_cli for a given sampler and configuration and return the JSON as dict.
    """
    m, n = B.shape
    tagpart = f"_{tag}" if tag else ""
    data_file = INPUTS_DIR / f"problem_m{m}_n{n}_{sampler}_seed{seed}{tagpart}.txt"
    write_data_file(B, c, x0, data_file)

    samples_file = None
    if collect_samples:
        samples_file = OUTPUTS_DIR / f"samples_m{m}_n{n}_{sampler}_seed{seed}{tagpart}.txt"

    cmd = [
        str(CLI),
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
