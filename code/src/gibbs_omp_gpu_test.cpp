#include <vector>
#include <random>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <omp.h>
#include <fstream>

using std::vector;

// --------------------------- Utilities ---------------------------

static double dot(const vector<double>& a, const vector<double>& b) {
    double s = 0.0;
    #pragma omp simd reduction(+:s)
    for (size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static int sample_from_probabilities(const vector<double>& p, std::mt19937_64& rng) {
    // assumes p is normalized (sum = 1)
    std::uniform_real_distribution<double> U(0.0, 1.0);
    double u = U(rng);
    double accum = 0.0;

    for (size_t i = 0; i < p.size(); ++i) {
        accum += p[i];
        if (u <= accum) {
            return static_cast<int>(i);
        }
    }

    return static_cast<int>(p.size() - 1);
}

static vector<double> flatten_cols(const vector<vector<double>>& cols) {
    const int n = (int)cols.size();
    const int m = (int)cols[0].size();
    vector<double> flat((size_t)n * m);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        const double* src = cols[i].data();
        double* dst = flat.data() + (size_t)i * m;
        #pragma omp simd
        for (int row = 0; row < m; ++row) dst[row] = src[row];
    }
    return flat;
}

// --------------------------- Precompute ---------------------------

struct Precomp {
    int m, n, r, tail_B;
    double sigma;

    vector<vector<double>> cols;   // b_i (length m)
    vector<double> norms2;         // ||b_i||^2
    vector<int> offsets;           // [-B/2, ..., +B/2]
    vector<vector<vector<double>>> tables; // probability tables
};

static Precomp precompute(const vector<vector<double>>& B, double sigma, int tail_B, int r) {
    if (tail_B % 2 != 0) {
        throw std::runtime_error("tail_B must be even");
    }

    Precomp pc;
    pc.m = static_cast<int>(B.size());
    pc.n = static_cast<int>(B[0].size());
    pc.r = r;
    pc.tail_B = tail_B;
    pc.sigma = sigma;

    // columns b_i
    pc.cols.assign(pc.n, vector<double>(pc.m, 0.0));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < pc.n; ++i) {
        for (int row = 0; row < pc.m; ++row) {
            pc.cols[i][row] = B[row][i];
        }
    }

    // norms^2
    pc.norms2.assign(pc.n, 0.0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < pc.n; ++i) {
        pc.norms2[i] = dot(pc.cols[i], pc.cols[i]);
    }

    // offsets: -B/2, ..., +B/2
    int half = tail_B / 2;
    pc.offsets.resize(tail_B + 1);
    for (int k = 0; k <= tail_B; ++k) {
        pc.offsets[k] = -half + k;
    }

    // probability tables
    pc.tables.assign(pc.n, vector<vector<double>>(r, vector<double>(pc.offsets.size(), 0.0)));

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < pc.n; ++i) {
        for (int j = 0; j < r; ++j) {
            double bi2 = pc.norms2[i];
            double shift = static_cast<double>(j) / static_cast<double>(r);

            // unnormalized weights
            double sumw = 0.0;
            #pragma omp simd reduction(+:sumw)
            for (size_t k = 0; k < pc.offsets.size(); ++k) {
                double t = static_cast<double>(pc.offsets[k]);
                double ex = -0.5 * (t - shift) * (t - shift) * (bi2 / (sigma * sigma));
                double w = std::exp(ex);
                pc.tables[i][j][k] = w;
                sumw += w;
            }

            // normalize
            if (sumw > 0.0) {
                #pragma omp simd
                for (size_t k = 0; k < pc.offsets.size(); ++k) {
                    pc.tables[i][j][k] /= sumw;
                }
            }
        }
    }

    return pc;
}

// ----------------------- Wrapper (+ Sampler) ----------------------

#include "../include/gibbs_samplers.hpp"

void run_gibbs_omp_gpu_test(
    const std::vector<std::vector<double>>& B,
    const std::vector<double>& c,
    std::vector<double>& x0,
    const GibbsParams& params,
    std::mt19937_64& rng,
    std::vector<std::vector<double>>* samples_out
) {
    const int m = static_cast<int>(B.size());
    if (m == 0) throw std::runtime_error("B has zero rows");
    const int n = static_cast<int>(B[0].size());
    if (static_cast<int>(c.size()) != m || static_cast<int>(x0.size()) != m) {
        throw std::runtime_error("Dimension mismatch in run_gibbs_omp_gpu");
    }

    const int num_chains  = std::max(1, params.num_chains);
    const int num_samples = std::max(1, params.num_samples);

    if (samples_out) {
        throw std::runtime_error("samples_out is not implemented for GPU sampler yet");
    }

    // Host-side precompute (shared across all chains)
    Precomp pc = precompute(B, params.sigma, params.tail_B, params.r);

    // Flatten columns B[:,i] (pc.cols is n x m)
    const int NM = pc.n * pc.m;
    vector<double> cols_flat(NM);
    for (int i = 0; i < pc.n; ++i) {
        for (int row = 0; row < pc.m; ++row) {
            cols_flat[(size_t)i * (size_t)pc.m + (size_t)row] = pc.cols[i][row];
        }
    }

    // Flatten states for all chains: x_flat[c*m + row], r_flat[c*m + row]
    const int CM = num_chains * m;
    vector<double> x_flat(CM);
    vector<double> r_flat(CM);

    for (int chain = 0; chain < num_chains; ++chain) {
        for (int row = 0; row < m; ++row) {
            x_flat[(size_t)chain * (size_t)m + (size_t)row] = x0[row];          // same init
            r_flat[(size_t)chain * (size_t)m + (size_t)row] = c[row] - x0[row]; // r = c - x
        }
    }

    // Per-chain RNGs for coordinate choice and table sampling
    std::vector<std::mt19937_64> rngs(num_chains);
    for (int chain = 0; chain < num_chains; ++chain) {
        rngs[chain].seed(rng());
    }
    std::uniform_int_distribution<int> pick_coord(0, n - 1);

    // Per-chain coordinate indices, dot products and deltas
    vector<int> coords(num_chains);
    vector<double> nums(num_chains);
    vector<double> deltas(num_chains);

    // Raw pointers for device mapping
    double* x_ptr    = x_flat.data();
    double* r_ptr    = r_flat.data();
    double* cols_ptr = cols_flat.data();

    // Keep big arrays resident on the device
    #pragma omp target data map(to: cols_ptr[0:NM]) map(tofrom: x_ptr[0:CM], r_ptr[0:CM])
    {
        for (int s = 0; s < num_samples; ++s) {
            for (int step = 0; step < params.tau; ++step) {

                // -----------------------------
                // 1) HOST: choose coordinate i_c for each chain
                // -----------------------------
                for (int chain = 0; chain < num_chains; ++chain) {
                    coords[chain] = pick_coord(rngs[chain]);
                }

                // -----------------------------
                // 2) DEVICE: compute num[c] = <r_c, b_{coords[c]}>
                // -----------------------------
                std::fill(nums.begin(), nums.end(), 0.0);

                int* coords_ptr    = coords.data();
                double* nums_ptr   = nums.data();

                #pragma omp target teams distribute parallel for collapse(2) \
                        map(to: coords_ptr[0:num_chains]) \
                        map(tofrom: nums_ptr[0:num_chains]) \
                        is_device_ptr(r_ptr, cols_ptr)
                for (int chain = 0; chain < num_chains; ++chain) {
                    for (int row = 0; row < m; ++row) {
                        const int i = coords_ptr[chain];
                        const double prod =
                            r_ptr[(size_t)chain * (size_t)m + (size_t)row] *
                            cols_ptr[(size_t)i * (size_t)m + (size_t)row];
                        #pragma omp atomic
                        nums_ptr[chain] += prod;
                    }
                }

                // -----------------------------
                // 3) HOST: compute delta[c] from nums[c] using tables
                // -----------------------------
                for (int chain = 0; chain < num_chains; ++chain) {
                    const int i   = coords[chain];
                    const double bi2 = pc.norms2[i];
                    const double d   = nums[chain] / bi2;
                    const double floor_d = std::floor(d);
                    const double k       = d - floor_d;

                    int j_star = 0;
                    double best = std::numeric_limits<double>::infinity();
                    for (int jj = 0; jj < pc.r; ++jj) {
                        const double cand = std::fabs(k - (double)jj / (double)pc.r);
                        if (cand < best) {
                            best = cand;
                            j_star = jj;
                        }
                    }
                    const int idx   = sample_from_probabilities(pc.tables[i][j_star], rngs[chain]);
                    const int t_off = pc.offsets[idx];
                    deltas[chain]   = floor_d + (double)t_off;
                }

                // -----------------------------
                // 4) DEVICE: update all chains x,r with their delta[c]
                // -----------------------------
                double* deltas_ptr = deltas.data();

                #pragma omp target teams distribute parallel for collapse(2) \
                        map(to: coords_ptr[0:num_chains], deltas_ptr[0:num_chains]) \
                        is_device_ptr(x_ptr, r_ptr, cols_ptr)
                for (int chain = 0; chain < num_chains; ++chain) {
                    for (int row = 0; row < m; ++row) {
                        const int i      = coords_ptr[chain];
                        const double delta = deltas_ptr[chain];
                        const double add =
                            delta * cols_ptr[(size_t)i * (size_t)m + (size_t)row];

                        x_ptr[(size_t)chain * (size_t)m + (size_t)row] += add;
                        r_ptr[(size_t)chain * (size_t)m + (size_t)row] -= add;
                    }
                }

            } // tau steps
        } // num_samples
    } // target data

    // After target-data region, x_flat/r_flat are copied back.
    // We return the final state of chain 0 as x0 (arbitrary).
    for (int row = 0; row < m; ++row) {
        x0[row] = x_flat[row]; // chain 0
    }
}
