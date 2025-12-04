#pragma once

#include <vector>
#include <random>

struct GibbsParams {
    double sigma;
    int r;
    int tail_B;
    int tau;
    int num_samples; // Number of recorded samples per chain
    int num_chains; // Number of independent chains to run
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

void run_gibbs_omp_gpu_test(
    const std::vector<std::vector<double>>& B,
    const std::vector<double>& c,
    std::vector<double>& x0,
    const GibbsParams& params,
    std::mt19937_64& rng,
    std::vector<std::vector<double>>* samples_out = nullptr
);
