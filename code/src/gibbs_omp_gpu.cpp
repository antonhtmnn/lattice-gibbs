#include <vector>
#include <random>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <fstream>
#include <cstdint>
#include <algorithm>
#include <omp.h>

#include "../include/gibbs_samplers.hpp"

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

static vector<double> flatten_tables(const Precomp& pc) {
    const int n = pc.n;
    const int r = pc.r;
    const size_t L = pc.offsets.size();

    vector<double> flat((size_t)n * (size_t)r * L);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < r; ++j) {
            const double* src = pc.tables[i][j].data();
            double* dst = flat.data() + ((size_t)i * (size_t)r + (size_t)j) * L;
            for (size_t k = 0; k < L; ++k) dst[k] = src[k];
        }
    }
    return flat;
}

#pragma omp declare target

static inline uint64_t xorshift64star(uint64_t& x) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    return x * 2685821657736338717ULL;
}

static inline int rand_int(uint64_t& x, int bound) {
    return (int)(xorshift64star(x) % (uint64_t)bound);
}

static inline double rand_u01(uint64_t& x) {
    // Generate a uniform double in [0, 1) from a 64-bit RNG output.
    // A IEEE-754 double has 53 bits of precision, so we keep the top 53 bits (drop 11 LSBs)
    // and scale by 2^-53.
    const uint64_t r = xorshift64star(x);
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

static inline void shuffle_perm(int* perm, int n, uint64_t& state) {
    // Fisher–Yates shuffle
    for (int i = n - 1; i > 0; --i) {
        int j = rand_int(state, i + 1);
        int tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
}

#pragma omp end declare target

static void gibbs_gpu_multi(
    int num_chains,
    int num_samples,
    int tau,
    int thinning,
    int scan_mode,           // 0=uniform, 1=cyclic, 2=randperm
    int m, int n, int r, int L,
    const double* cols_ptr,  // [n*m]
    const double* norms_ptr, // [n]
    const int*    offs_ptr,  // [L]
    const double* tab_ptr,   // [n*r*L]
    int* perm_ptr,           // [num_chains*n] (only used for randperm; can be nullptr otherwise)
    double* x_ptr,           // [num_chains*m] (in/out)
    double* rv_ptr,          // [num_chains*m] (in/out), residual r = c - x
    uint64_t* seed_ptr,      // [num_chains] (in/out)
    double* out_ptr          // [num_chains*num_samples*m] (optional, can be nullptr)
) {
    // Launch an OpenMP target kernel on the device: one team per chain, up to 256 threads per team
    #pragma omp target teams num_teams(num_chains) thread_limit(256) \
    is_device_ptr(cols_ptr, norms_ptr, offs_ptr, tab_ptr, perm_ptr, x_ptr, rv_ptr, seed_ptr, out_ptr)
    {
        const int chain = omp_get_team_num();
        if (chain >= num_chains) return;

        // Chain's 'data region' + RNG + scan
        double* xch  = x_ptr  + (size_t)chain * (size_t)m;
        double* rch  = rv_ptr + (size_t)chain * (size_t)m;
        uint64_t state = seed_ptr[chain];
        int cyclic_pos = 0;
        int perm_pos   = 0;
        int* perm = nullptr;
        if (scan_mode == 2 && perm_ptr) {
            perm = perm_ptr + (size_t)chain * (size_t)n;
        }

        // Shared temporaries across threads
        int i_sel = 0;
        double bi2 = 1.0;
        double num = 0.0;
        double delta = 0.0;

        #pragma omp parallel
        {
            // Semantics: before sample 0 -> tau steps; before sample s>0 -> thinning steps
            int steps_before = tau;

            for (int s = 0; s < num_samples; ++s) {
                for (int step = 0; step < steps_before; ++step) {

                    // 1) Choose coordinate (1 thread)
                    #pragma omp single
                    {
                        if (scan_mode == 0) {
                            // 0) uniform random scan
                            i_sel = rand_int(state, n);

                        } else if (scan_mode == 1) {
                            // 1) cyclic scan
                            i_sel = cyclic_pos++;
                            if (cyclic_pos == n) cyclic_pos = 0;

                        } else {
                            // 2) random-permutation scan (shuffle per sweep)
                            if (perm) {
                                if (perm_pos == 0) {
                                    shuffle_perm(perm, n, state);
                                }
                                i_sel = perm[perm_pos++];
                                if (perm_pos == n) perm_pos = 0;
                            } else {
                                // Safety fallback (should not happen if host mapped perm_ptr correctly)
                                i_sel = rand_int(state, n);
                            }
                        }

                        bi2 = norms_ptr[i_sel];
                    }

                    // 2) Compute num = <r, b_i> (in parallel)
                    #pragma omp single
                    { num = 0.0; }
                    #pragma omp barrier

                    #pragma omp for reduction(+:num)
                    for (int t = 0; t < m; ++t) {
                        num += rch[t] * cols_ptr[(size_t)i_sel * (size_t)m + (size_t)t];
                    }

                    // 3) Compute delta via tables + RNG (on 1 thread)
                    #pragma omp single
                    {
                        const double d       = num / bi2;
                        const double floor_d = floor(d);
                        const double k       = d - floor_d;

                        int j_star = 0;
                        double best = 1e300;
                        for (int j = 0; j < r; ++j) {
                            const double cand = fabs(k - (double)j / (double)r);
                            if (cand < best) { best = cand; j_star = j; }
                        }

                        const double* p = tab_ptr + (((size_t)i_sel * (size_t)r + (size_t)j_star) * (size_t)L);

                        const double u = rand_u01(state);
                        double accum = 0.0;
                        int idx = L - 1;
                        for (int kk = 0; kk < L; ++kk) {
                            accum += p[kk];
                            if (u <= accum) { idx = kk; break; }
                        }

                        const int t_off = offs_ptr[idx];
                        delta = floor_d + (double)t_off;
                    }

                    // 4) Update x and r (in parallel)
                    #pragma omp for
                    for (int row = 0; row < m; ++row) {
                        const double add = delta * cols_ptr[(size_t)i_sel * (size_t)m + (size_t)row];
                        xch[row] += add;
                        rch[row] -= add;
                    }
                }

                // 5) Store samples (in parallel; optional)
                if (out_ptr) {
                    double* out = out_ptr + ((size_t)chain * (size_t)num_samples + (size_t)s) * (size_t)m;
                    #pragma omp for
                    for (int row = 0; row < m; ++row) out[row] = xch[row];
                }

                // After first sample, switch to thinning steps between samples
                steps_before = thinning;
            }

            #pragma omp single
            { seed_ptr[chain] = state; }
        }
    }
}

// --------------------------- Wrapper ---------------------------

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
    const int thinning = std::max(1, params.thinning);
    const int scan_mode = static_cast<int>(params.scan);

    // 1) Precompute
    Precomp pc = precompute(B, params.sigma, params.tail_B, params.r);

    // 2) Flatten for device
    vector<double> cols_flat = flatten_cols(pc.cols);          // [n*m]
    vector<double> tab_flat  = flatten_tables(pc);             // [n*r*L]
    const int L = (int)pc.offsets.size();

    // 3) Set up data for multi-team execution (each chain has its own 'data region' + RNG)
    vector<double> x_all((size_t)num_chains * (size_t)m);      // [num_chains*m]
    vector<double> r_all((size_t)num_chains * (size_t)m);      // [num_chains*m]
    for (int ch = 0; ch < num_chains; ++ch) {
        for (int row = 0; row < m; ++row) {
            x_all[(size_t)ch*m + row] = x0[row];
            r_all[(size_t)ch*m + row] = c[row] - x0[row];
        }
    }

    vector<uint64_t> seeds(num_chains);
    for (int ch = 0; ch < num_chains; ++ch) seeds[ch] = (uint64_t)rng();

    // 4) Flatten output to [num_chains*num_samples*m] (optional)
    vector<double> out_flat;
    if (samples_out) out_flat.resize((size_t)num_chains * (size_t)num_samples * (size_t)m);

    // 5) Set up raw ptrs
    double* x_ptr = x_all.data();
    double* r_ptr = r_all.data();
    uint64_t* seed_ptr = seeds.data();

    const double* cols_ptr  = cols_flat.data();
    const double* norms_ptr = pc.norms2.data();
    const int*    offs_ptr  = pc.offsets.data();
    const double* tab_ptr   = tab_flat.data();

    double* out_ptr = samples_out ? out_flat.data() : nullptr;

    vector<int> perm_all;
    int* perm_ptr = nullptr;
    size_t PN = 0;

    if (scan_mode == 2) { // RandomPermutation
        PN = (size_t)num_chains * (size_t)n;
        perm_all.resize(PN);
        for (int ch = 0; ch < num_chains; ++ch) {
            for (int i = 0; i < n; ++i) {
                perm_all[(size_t)ch * (size_t)n + (size_t)i] = i;
            }
        }
        perm_ptr = perm_all.data();
    }

    const size_t NM = (size_t)n * (size_t)m;
    const size_t NT = (size_t)n * (size_t)pc.r * (size_t)L;
    const size_t NC = (size_t)num_chains * (size_t)m;
    const size_t OUT = (size_t)num_chains * (size_t)num_samples * (size_t)m;

    // 6) Offload
    if (samples_out) {
        if (scan_mode == 2) {
            // with samples + randperm
            #pragma omp target data \
                map(to: cols_ptr[0:NM], norms_ptr[0:n], offs_ptr[0:L], tab_ptr[0:NT], perm_ptr[0:PN]) \
                map(tofrom: x_ptr[0:NC], r_ptr[0:NC], seed_ptr[0:num_chains]) \
                map(from: out_ptr[0:OUT]) \
                use_device_ptr(cols_ptr, norms_ptr, offs_ptr, tab_ptr, perm_ptr, x_ptr, r_ptr, seed_ptr, out_ptr)
            {
                gibbs_gpu_multi(num_chains, num_samples, params.tau, thinning, scan_mode,
                                m, n, pc.r, L,
                                cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                                perm_ptr,
                                x_ptr, r_ptr, seed_ptr, out_ptr);
            }
        } else {
            // with samples + uniform/cyclic
            #pragma omp target data \
                map(to: cols_ptr[0:NM], norms_ptr[0:n], offs_ptr[0:L], tab_ptr[0:NT]) \
                map(tofrom: x_ptr[0:NC], r_ptr[0:NC], seed_ptr[0:num_chains]) \
                map(from: out_ptr[0:OUT]) \
                use_device_ptr(cols_ptr, norms_ptr, offs_ptr, tab_ptr, x_ptr, r_ptr, seed_ptr, out_ptr)
            {
                gibbs_gpu_multi(num_chains, num_samples, params.tau, thinning, scan_mode,
                                m, n, pc.r, L,
                                cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                                nullptr,
                                x_ptr, r_ptr, seed_ptr, out_ptr);
            }
        }

        // Convert out_flat to samples_out (vector<vector<double>>)
        samples_out->clear();
        samples_out->resize((size_t)num_chains * (size_t)num_samples, vector<double>(m));
        for (int ch = 0; ch < num_chains; ++ch) {
            for (int s = 0; s < num_samples; ++s) {
                auto& dst = (*samples_out)[(size_t)ch * (size_t)num_samples + (size_t)s];
                const double* src = out_flat.data() + ((size_t)ch * (size_t)num_samples + (size_t)s) * (size_t)m;
                for (int row = 0; row < m; ++row) dst[row] = src[row];
            }
        }

    } else {
        if (scan_mode == 2) {
            // no samples + randperm
            #pragma omp target data \
                map(to: cols_ptr[0:NM], norms_ptr[0:n], offs_ptr[0:L], tab_ptr[0:NT], perm_ptr[0:PN]) \
                map(tofrom: x_ptr[0:NC], r_ptr[0:NC], seed_ptr[0:num_chains]) \
                use_device_ptr(cols_ptr, norms_ptr, offs_ptr, tab_ptr, perm_ptr, x_ptr, r_ptr, seed_ptr)
            {
                gibbs_gpu_multi(num_chains, num_samples, params.tau, thinning, scan_mode,
                                m, n, pc.r, L,
                                cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                                perm_ptr,
                                x_ptr, r_ptr, seed_ptr, nullptr);
            }
        } else {
            // no samples + uniform/cyclic
            #pragma omp target data \
                map(to: cols_ptr[0:NM], norms_ptr[0:n], offs_ptr[0:L], tab_ptr[0:NT]) \
                map(tofrom: x_ptr[0:NC], r_ptr[0:NC], seed_ptr[0:num_chains]) \
                use_device_ptr(cols_ptr, norms_ptr, offs_ptr, tab_ptr, x_ptr, r_ptr, seed_ptr)
            {
                gibbs_gpu_multi(num_chains, num_samples, params.tau, thinning, scan_mode,
                                m, n, pc.r, L,
                                cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                                nullptr,
                                x_ptr, r_ptr, seed_ptr, nullptr);
            }
        }
    }
}
