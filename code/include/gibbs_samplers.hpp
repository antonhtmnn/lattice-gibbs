#pragma once

#include <vector>
#include <random>

enum class ScanStrategy : int {
    UniformRandom = 0,
    Cyclic = 1,
    RandomPermutation = 2
};

enum class GpuRng : int {
    Philox = 0,
    Xoshiro256pp = 1,
    PCG32 = 2
};

struct GibbsParams {
    double sigma;
    int r;
    int tail_B;
    int tau;
    int num_samples; // Number of recorded samples per chain
    int num_chains; // Number of independent chains to run
    int thinning = 1; // keep every thinning-th sample after burn-in
    ScanStrategy scan = ScanStrategy::UniformRandom;
    GpuRng gpu_rng = GpuRng::Philox; // has effect only for omp_gpu; baseline + omp_cpu can ignore it
};

void run_gibbs_baseline(
    const std::vector<std::vector<double>>& B,
    const std::vector<double>& c,
    std::vector<double>& x0,
    const GibbsParams& params,
    std::mt19937_64& rng,
    std::vector<std::vector<double>>* samples_out = nullptr
);

void run_gibbs_omp_cpu(
    const std::vector<std::vector<double>>& B,
    const std::vector<double>& c,
    std::vector<double>& x0,
    const GibbsParams& params,
    std::mt19937_64& rng,
    std::vector<std::vector<double>>* samples_out = nullptr
);

void run_gibbs_omp_gpu(
    const std::vector<std::vector<double>>& B,
    const std::vector<double>& c,
    std::vector<double>& x0,
    const GibbsParams& params,
    std::mt19937_64& rng,
    std::vector<std::vector<double>>* samples_out = nullptr
);
