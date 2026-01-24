#include <vector>
#include <random>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <fstream>
#include <omp.h>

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

// --------------------------- Sampler ---------------------------

static vector<double> gibbs_sampler(
    const vector<vector<double>>& B,
    double sigma,
    const vector<double>& c,
    const vector<double>& x0,
    int tau,
    int tail_B,
    int r,
    std::mt19937_64& rng
) {
    const int m = (int)B.size();
    const int n = (int)B[0].size();

    // Host: precompute
    Precomp pc = precompute(B, sigma, tail_B, r);

    // Host: flatten columns once for device-friendly access: cols_flat[i*m + row] = b_i[row]
    vector<double> cols_flat = flatten_cols(pc.cols);
    const size_t NM = (size_t)n * (size_t)m;

    // Host: compute state and residual: r = c - x
    vector<double> x = x0;
    vector<double> rvec = c;
    #pragma omp simd
    for (int i = 0; i < m; ++i) rvec[i] -= x[i];

    // Raw pointers for OpenMP mapping
    double*       x_ptr    = x.data();
    double*       r_ptr    = rvec.data();
    const double* cols_ptr = cols_flat.data();

    std::uniform_int_distribution<int> pick_coord(0, n - 1);

    // Keep big arrays resident on device across all Gibbs steps.
    #pragma omp target data map(to: cols_ptr[0:NM]) map(tofrom: x_ptr[0:m], r_ptr[0:m])
    {
        #pragma omp target data use_device_addr(x_ptr, r_ptr, cols_ptr)
        {
            for (int step = 0; step < tau; ++step) {

                // Host: choose coordinate and fetch scalar norm
                const int i = pick_coord(rng);
                const double bi2 = pc.norms2[i];

                // Device: num = <rvec, b_i>
                double num = 0.0;
                #pragma omp target teams loop reduction(+:num) is_device_ptr(r_ptr, cols_ptr)
                for (int t = 0; t < m; ++t) {
                    num += r_ptr[t] * cols_ptr[(size_t)i * (size_t)m + (size_t)t];
                }

                // Host: compute delta via tables + RNG (sequential)
                const double d       = num / bi2;
                const double floor_d = std::floor(d);
                const double k       = d - floor_d;

                int j_star = 0;
                double best = std::numeric_limits<double>::infinity();
                for (int j = 0; j < r; ++j) {
                    const double cand = std::fabs(k - (double)j / (double)r);
                    if (cand < best) {
                        best = cand;
                        j_star = j;
                    }
                }
                const int idx   = sample_from_probabilities(pc.tables[i][j_star], rng);
                const int t_off = pc.offsets[idx];
                const double delta = floor_d + (double)t_off;

                // Device: x += delta * b_i ; r -= delta * b_i (to keep r = c - x)
                if (delta != 0.0) {
                    #pragma omp target teams loop is_device_ptr(x_ptr, r_ptr, cols_ptr)
                    for (int row = 0; row < m; ++row) {
                        const double add = delta * cols_ptr[(size_t)i * (size_t)m + (size_t)row];
                        x_ptr[row] += add;
                        r_ptr[row] -= add;
                    }
                }
            }
        } // use_device_addr
    } // target data

    return x;
}

// --------------------------- Wrapper ---------------------------

#include "../include/gibbs_samplers.hpp"

void run_gibbs_omp_gpu(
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

    // Prepare storage for samples
    if (samples_out) {
        samples_out->clear();
        samples_out->reserve(
            static_cast<std::size_t>(num_chains) *
            static_cast<std::size_t>(num_samples)
        );
    }

    for (int chain = 0; chain < num_chains; ++chain) {
        std::vector<double> x = x0;
        std::mt19937_64 chain_rng(rng());

        for (int s = 0; s < num_samples; ++s) {
            x = gibbs_sampler(
                B,
                params.sigma,
                c,
                x,
                params.tau,
                params.tail_B,
                params.r,
                chain_rng
            );

            if (samples_out) {
                samples_out->push_back(x);
            }
        }
    }
}
