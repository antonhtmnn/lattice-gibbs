# lattice-gibbs

Efficient **Gibbs samplers for the discrete Gaussian on lattices**, implemented in **C++** with
- a **serial CPU** variant (`baseline`)
- an **OpenMP CPU** variant (`omp_cpu`)
- an **OpenMP GPU offload** variant (`omp_gpu`)

A small command-line tool runs the samplers and prints a single JSON record per run.
A Python wrapper generates inputs, calls the CLI, and stores outputs/plots.

---

## Repository layout

```
.
├── CMakeLists.txt
├── include/
│   └── gibbs_samplers.hpp
├── src/
│   ├── gibbs_cli.cpp
│   ├── gibbs_svp.cpp
│   ├── gibbs_baseline.cpp
│   ├── gibbs_omp_cpu.cpp
│   └── gibbs_omp_gpu.cpp
├── scripts/
│   └── lattice_gibbs.py
├── notebooks/
│   ├── svp_challenge.ipynb
│   ├── svp_challenge_README.md
│   └── *.ipynb                 # correctness, convergence, performance tests
└── data/
    ├── inputs/         # generated problem instances (B,c,x0)
    ├── outputs/        # CSV/JSONL from runs
    ├── svp_challenge/  # TU Darmstadt SVP challenge input files
    ├── svp_runs/       # per-run folders produced by svp_challenge.ipynb
    └── plots/          # figures (pdf/png)
```

---

## How it is layered

1. **C++ core** (`src/gibbs_*.cpp`, interface in `include/gibbs_samplers.hpp`)  
   Implements the actual Gibbs updates and variants.

2. **CLI** (`src/gibbs_cli.cpp` → `build/gibbs_cli`)  
   - parses parameters,
   - optionally reads `B,c,x0` from a file,
   - runs the selected sampler,
   - prints exactly **one JSON** line to `stdout`,
   - optionally writes samples to a file.

3. **SVP driver binary** (`src/gibbs_svp.cpp` → `build/gibbs_svp`)
   A specialized binary used by the SVP challenge notebook. It
   streams live progress events during long-running searches and
   tracks the current best (shortest) non-zero lattice vector.
   See the SVP challenge section below.

4. **Python wrapper** (`scripts/lattice_gibbs.py`)
   - writes `B,c,x0` into `data/inputs/`,
   - calls `build/gibbs_cli`,
   - stores run outputs into `data/outputs/`,
   - returns results as a Python `dict` (and optionally the samples as a NumPy array).

5. **Notebooks** (`notebooks/*.ipynb`)
   Use the Python wrapper for reproducible experiments and plots (`data/plots/`).
   Covers correctness, convergence and performance tests, plus the SVP
   challenge application.

---

## Build

### Requirements
- CMake ≥ 3.20
- NVIDIA HPC SDK (NVHPC) with `nvc++` (C++20) and OpenMP target offload support
- For running `omp_gpu`: an NVIDIA GPU supported by your NVHPC installation + appropriate driver/runtime
- For the SVP challenge notebook: `fpylll` (installed into your Python environment)

### NVIDIA GPU architecture (`-gpu=ccXY`)
The build is GPU-architecture-specific. `-gpu=cc120` targets compute capability 12.0.
If your NVIDIA GPU has a different compute capability, change `ccXY` in `CMakeLists.txt` accordingly.

### Other compilers
Building with other compilers is currently not guaranteed and may require small compatibility fixes.

### Build commands (from repo root)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Binaries:

```bash
./build/gibbs_cli    # generic sampler CLI
./build/gibbs_svp    # SVP challenge driver binary
```

### Offload control (debugging)
You can disable offload at runtime:

```bash
export OMP_TARGET_OFFLOAD=DISABLED
```

This makes OpenMP target regions execute on the host (useful to isolate offload-related issues).

---

## Reference environment

All experiments reported in the accompanying bachelor's thesis were
carried out on the following machine. This is provided as a reference
point for reproducibility; the code itself is not tied to this
configuration.

### Hardware

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 5 1600 (6 cores / 12 threads, 3.2–3.6 GHz, Zen 1 / `znver1`) |
| Memory | 16 GiB DDR4-3200 (2 × 8 GiB) |
| GPU | NVIDIA GeForce RTX 5090, 32 GiB GDDR7, compute capability 12.0 |
| Mainboard | ASRock B450M Pro4 (PCIe 3.0 x16 link to GPU) |
| GPU driver | 590.48.01 |

> **PCIe note.** The RTX 5090 supports PCIe 5.0, but the AM4 mainboard
> and Ryzen 1600 CPU limit the host–device link to PCIe 3.0 x16
> (≈ 16 GB/s peak). This dominates the cost of `omp_gpu` runs that
> transfer samples back to the host.

### Software

| Tool | Version |
|---|---|
| OS / kernel | Arch Linux, 6.12.57-1-lts |
| NVIDIA HPC SDK (`nvc++`) | 25.11-0 |
| CMake | 3.20+ |
| CPython | 3.14.2 |
| `numpy` | 2.4.1 |
| `scipy` | 1.17.0 |
| `pandas` | 3.0.0 |
| `matplotlib` | 3.10.8 |
| `fpylll` | 0.6.4 |

All three sampler variants (`baseline`, `omp_cpu`, `omp_gpu`) are
compiled with `nvc++` under C++20; the GPU build uses `-gpu=cc120`
matching compute capability 12.0.

---

## Run via CLI (`build/gibbs_cli`)

### Usage

```text
Usage: gibbs_cli sampler m n sigma r tail_B tau num_samples num_chains scan [gpu_rng] thinning seed [data.txt] [samples.txt]
  sampler      : baseline | omp_cpu | omp_gpu
  m, n         : lattice dimension (rows, cols of B)
  sigma        : smoothing parameter
  r            : refinement parameter
  tail_B       : truncation parameter B (must be even)
  tau          : burn-in steps per chain
  num_samples  : number of recorded samples per chain
  num_chains   : number of independent chains
  scan         : uniform | cyclic | randperm
  gpu_rng      : philox | xoshiro | pcg   (optional; only used by omp_gpu)
  thinning     : keep every thinning-th sample after burn-in
  seed         : RNG seed (unsigned long long)
  data.txt     : optional; if given, read B,c,x0 from file
                 layout: B(m*n) row-major, then c(m), then x0(m)
  samples.txt  : optional; if given, store recorded samples in this file
```

### Examples

**1) Minimal run (no input file, no samples):**
```bash
./build/gibbs_cli baseline 64 64 4.0 16 20 10 100 1 uniform 1 42
```

**2) GPU run with explicit GPU RNG:**
```bash
./build/gibbs_cli omp_gpu 64 64 4.0 16 20 10 100 8 uniform philox 1 42
```

**3) Provide an input file and store samples:**
```bash
./build/gibbs_cli omp_gpu 64 64 4.0 16 20 10 100 8 randperm philox 1 42 \
  data/inputs/problem_m64_n64_seed42.txt \
  data/outputs/samples_m64_n64_seed42.txt
```

### CLI output contract
- `stdout`: exactly **one JSON object** (one line).
- `stderr`: errors/warnings/debug output.

---

## Input file format (`data.txt`)

If `data.txt` is provided, the CLI reads:

1. `B` as **m lines**, each with **n floats** (row-major)
2. blank line
3. `c` as **one line** with **m floats**
4. blank line
5. `x0` as **one line** with **m floats**

This is exactly what the Python wrapper writes.

---

## Use from Python / notebooks

### Directory conventions

`lattice_gibbs.py` should define and create:

```python
ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build" / "gibbs_cli"

DATA_DIR    = ROOT / "data"
INPUTS_DIR  = DATA_DIR / "inputs"
OUTPUTS_DIR = DATA_DIR / "outputs"
PLOTS_DIR   = DATA_DIR / "plots"
```

### Import in notebooks

Notebooks live in `notebooks/`, the wrapper lives in `scripts/`.
In a notebook:

```python
from pathlib import Path
import sys

ROOT = Path("..").resolve()                 # repo root
sys.path.insert(0, str(ROOT / "scripts"))   # allow `import lattice_gibbs`

import lattice_gibbs as lg
```

### Minimal Python usage

```python
import numpy as np

n = 64
B  = np.eye(n, dtype=float)
c  = np.zeros(n, dtype=float)
x0 = np.zeros(n, dtype=float)

res = lg.run_gibbs(
    sampler="omp_gpu",
    B=B, c=c, x0=x0,
    sigma=4.0,
    r=16,
    tail_B=20,
    tau=10,
    num_samples=200,
    num_chains=8,
    scan="uniform",
    thinning=1,
    seed=42,
    gpu_rng="philox",        # only used by omp_gpu
    collect_samples=False,   # True -> writes + loads samples
    tag="smoke",
)

print(res["sampler"], res.get("runtime_sec"))
```

---

## Scan strategies

- `uniform`: random coordinate each step  
- `cyclic`: deterministic 0..n−1 repeat  
- `randperm`: shuffle a permutation per sweep, then iterate it  

Note: in **1D** (`n=1`), `cyclic` and `randperm` are equivalent.

---

## GPU RNG selection (omp_gpu only)

For reproducible and meaningful GPU comparisons, `omp_gpu` supports:

- `philox`: counter-based, parallel-friendly
- `xoshiro`: fast state-based generator
- `pcg`: compact state, good statistical quality

`baseline` and `omp_cpu` intentionally keep their existing RNGs; RNG switching is only for `omp_gpu`.

---

## SVP challenge application

Beyond the generic sampler CLI, the repository ships a dedicated
driver for the **Shortest Vector Problem** on [TU Darmstadt SVP
challenge](https://latticechallenge.org/svp-challenge/index.php)
instances. It reduces the input basis, then applies our Gibbs
sampler under a geometric `sigma`-shrinking schedule, searching for
short non-zero lattice vectors under a target bound.

The driver is split into two parts:

- **C++ binary** `build/gibbs_svp` — runs a single sigma stage,
  keeps chain state across batches within the stage, and streams
  live progress events plus new-best-vector events to stdout.
- **Notebook** `notebooks/svp_challenge.ipynb` — loads a challenge
  file, performs LLL/BKZ reduction via `fpylll`, orchestrates the
  sigma schedule, invokes the binary per stage, renders a live plot,
  and manages stopping criteria (bound reached, stagnation, flat
  window, sample cap, manual skip).

For setup, usage, stopping rules, output layout, and plot details,
see **`notebooks/svp_challenge_README.md`**.