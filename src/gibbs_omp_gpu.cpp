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

// ---------- common helpers ----------
static inline uint64_t splitmix64_next(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

// Convert 64-bit to double in [0,1)
static inline double u64_to_u01(uint64_t r) {
    // A IEEE-754 double has 53 bits of precision, so we keep the top 53 bits (drop 11 LSBs)
    // and scale by 2^-53.
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

// Bounded int from u32 (fast; slight bias unless rejection is used; fine for coordinate choices)
static inline int u32_to_int_bound(uint32_t x, int bound) {
    // multiply-high mapping: floor(x * bound / 2^32)
    return (int)(((uint64_t)x * (uint64_t)bound) >> 32);
}

// ---------- Philox 4x32-10 ----------
struct PhiloxRNG {
    uint32_t ctr0, ctr1, ctr2, ctr3;
    uint32_t key0, key1;
    uint32_t buf0, buf1, buf2, buf3;
    int idx; // 0..4

    static inline void mulhilo(uint32_t a, uint32_t b, uint32_t& hi, uint32_t& lo) {
        uint64_t p = (uint64_t)a * (uint64_t)b;
        hi = (uint32_t)(p >> 32);
        lo = (uint32_t)p;
    }

    static inline void round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                             uint32_t k0, uint32_t k1) {
        const uint32_t M0 = 0xD2511F53u;
        const uint32_t M1 = 0xCD9E8D57u;

        uint32_t hi0, lo0, hi1, lo1;
        mulhilo(M0, c0, hi0, lo0);
        mulhilo(M1, c2, hi1, lo1);

        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;

        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }

    static inline void bumpkey(uint32_t& k0, uint32_t& k1) {
        const uint32_t W0 = 0x9E3779B9u;
        const uint32_t W1 = 0xBB67AE85u;
        k0 += W0;
        k1 += W1;
    }

    inline void init(uint64_t seed, uint64_t stream_id) {
        // Derive key from seed; counter from stream_id
        uint64_t sm = seed ^ (0x9E3779B97F4A7C15ULL * (stream_id + 1ULL));
        uint64_t a = splitmix64_next(sm);

        key0 = (uint32_t)(a);
        key1 = (uint32_t)(a >> 32);

        // Start counter at 0 but mix in stream_id to avoid overlap
        ctr0 = 0u;
        ctr1 = (uint32_t)stream_id;
        ctr2 = (uint32_t)(stream_id >> 32);
        ctr3 = 0u;

        idx = 4; // Force refill on first use
    }

    inline void incr_counter() {
        ctr0++;
        if (ctr0 == 0u) {
            ctr1++;
            if (ctr1 == 0u) {
                ctr2++;
                if (ctr2 == 0u) ctr3++;
            }
        }
    }

    inline void refill() {
        uint32_t c0 = ctr0, c1 = ctr1, c2 = ctr2, c3 = ctr3;
        uint32_t k0 = key0, k1 = key1;

        // 10 rounds
        for (int r = 0; r < 10; ++r) {
            round(c0, c1, c2, c3, k0, k1);
            bumpkey(k0, k1);
        }

        buf0 = c0; buf1 = c1; buf2 = c2; buf3 = c3;
        idx = 0;

        incr_counter();
    }

    inline uint32_t next_u32() {
        if (idx >= 4) refill();
        uint32_t out;
        if      (idx == 0) out = buf0;
        else if (idx == 1) out = buf1;
        else if (idx == 2) out = buf2;
        else               out = buf3;
        idx++;
        return out;
    }

    inline uint64_t next_u64() {
        uint64_t hi = (uint64_t)next_u32();
        uint64_t lo = (uint64_t)next_u32();
        return (hi << 32) | lo;
    }

    inline double next_u01() { return u64_to_u01(next_u64()); }

    inline int next_int(int bound) {
        return u32_to_int_bound(next_u32(), bound);
    }

    inline uint64_t save() const {
        // Pack something stable enough
        return ((uint64_t)ctr1 << 32) ^ (uint64_t)ctr0 ^ ((uint64_t)key0 << 1) ^ ((uint64_t)key1 << 33);
    }
};

// ---------- xoshiro256++ ----------
struct Xoshiro256ppRNG {
    uint64_t s0, s1, s2, s3;

    inline void init(uint64_t seed, uint64_t stream_id) {
        uint64_t sm = seed ^ (0x9E3779B97F4A7C15ULL * (stream_id + 1ULL));
        s0 = splitmix64_next(sm);
        s1 = splitmix64_next(sm);
        s2 = splitmix64_next(sm);
        s3 = splitmix64_next(sm);
        // Avoid all-zero
        if ((s0 | s1 | s2 | s3) == 0ULL) s0 = 1ULL;
    }

    inline uint64_t next_u64() {
        const uint64_t result = rotl64(s0 + s3, 23) + s0;
        const uint64_t t = s1 << 17;

        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;

        s2 ^= t;
        s3 = rotl64(s3, 45);

        return result;
    }

    inline uint32_t next_u32() { return (uint32_t)(next_u64() >> 32); }

    inline double next_u01() { return u64_to_u01(next_u64()); }

    inline int next_int(int bound) { return u32_to_int_bound(next_u32(), bound); }

    inline uint64_t save() const { return s0 ^ s1 ^ s2 ^ s3; }
};

// ---------- PCG32 (setseq) ----------
struct PCG32RNG {
    uint64_t state;
    uint64_t inc;

    static inline uint32_t rotr32(uint32_t x, uint32_t r) {
        return (x >> r) | (x << ((-r) & 31u));
    }

    inline void init(uint64_t seed, uint64_t stream_id) {
        uint64_t sm = seed ^ (0x9E3779B97F4A7C15ULL * (stream_id + 1ULL));
        uint64_t initstate = splitmix64_next(sm);
        uint64_t initseq   = splitmix64_next(sm);

        state = 0ULL;
        inc   = (initseq << 1u) | 1u;
        (void)next_u32();
        state += initstate;
        (void)next_u32();
    }

    inline uint32_t next_u32() {
        uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = (uint32_t)(oldstate >> 59u);
        return rotr32(xorshifted, rot);
    }

    inline uint64_t next_u64() {
        uint64_t hi = (uint64_t)next_u32();
        uint64_t lo = (uint64_t)next_u32();
        return (hi << 32) | lo;
    }

    inline double next_u01() { return u64_to_u01(next_u64()); }

    inline int next_int(int bound) { return u32_to_int_bound(next_u32(), bound); }

    inline uint64_t save() const { return state ^ inc; }
};

#pragma omp end declare target

template <class RNG>
static void gibbs_gpu_multi_impl(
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
    double* rv_ptr,          // [num_chains*m] (in/out)
    uint64_t* seed_ptr,      // [num_chains] (in/out)
    double* out_ptr          // [num_chains*num_samples*m] (optional)
) {
    #pragma omp target teams num_teams(num_chains) thread_limit(256) \
        is_device_ptr(cols_ptr, norms_ptr, offs_ptr, tab_ptr, perm_ptr, x_ptr, rv_ptr, seed_ptr, out_ptr)
    {
        const int chain = omp_get_team_num();
        if (chain >= num_chains) return;

        double* xch  = x_ptr  + (size_t)chain * (size_t)m;
        double* rch  = rv_ptr + (size_t)chain * (size_t)m;

        // RNG per chain (shared within team, used only in omp single regions)
        RNG rng;
        rng.init(seed_ptr[chain], (uint64_t)chain);

        int cyclic_pos = 0;
        int perm_pos   = 0;

        int* perm = nullptr;
        if (scan_mode == 2 && perm_ptr) {
            perm = perm_ptr + (size_t)chain * (size_t)n;
        }

        int i_sel = 0;
        double bi2 = 1.0;
        double num = 0.0;
        double delta = 0.0;

        #pragma omp parallel
        {
            int steps_before = tau;

            for (int s = 0; s < num_samples; ++s) {
                for (int step = 0; step < steps_before; ++step) {

                    // 1) choose coordinate
                    #pragma omp single
                    {
                        if (scan_mode == 0) {
                            i_sel = rng.next_int(n);

                        } else if (scan_mode == 1) {
                            i_sel = cyclic_pos++;
                            if (cyclic_pos == n) cyclic_pos = 0;

                        } else {
                            // random-permutation: shuffle at start of each sweep
                            if (perm) {
                                if (perm_pos == 0) {
                                    // Fisher–Yates shuffle
                                    for (int i = n - 1; i > 0; --i) {
                                        int j = rng.next_int(i + 1);
                                        int tmp = perm[i];
                                        perm[i] = perm[j];
                                        perm[j] = tmp;
                                    }
                                }
                                i_sel = perm[perm_pos++];
                                if (perm_pos == n) perm_pos = 0;
                            } else {
                                // fallback
                                i_sel = rng.next_int(n);
                            }
                        }

                        bi2 = norms_ptr[i_sel];
                    }

                    // 2) num = <r, b_i>
                    #pragma omp single
                    { num = 0.0; }
                    #pragma omp barrier

                    #pragma omp for reduction(+:num)
                    for (int t = 0; t < m; ++t) {
                        num += rch[t] * cols_ptr[(size_t)i_sel * (size_t)m + (size_t)t];
                    }

                    // 3) sample delta using tables + RNG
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

                        const double u = rng.next_u01();
                        double accum = 0.0;
                        int idx = L - 1;
                        for (int kk = 0; kk < L; ++kk) {
                            accum += p[kk];
                            if (u <= accum) { idx = kk; break; }
                        }

                        const int t_off = offs_ptr[idx];
                        delta = floor_d + (double)t_off;
                    }

                    // 4) update x and residual
                    #pragma omp for
                    for (int row = 0; row < m; ++row) {
                        const double add = delta * cols_ptr[(size_t)i_sel * (size_t)m + (size_t)row];
                        xch[row] += add;
                        rch[row] -= add;
                    }
                }

                // 5) store sample
                if (out_ptr) {
                    double* out = out_ptr + ((size_t)chain * (size_t)num_samples + (size_t)s) * (size_t)m;
                    #pragma omp for
                    for (int row = 0; row < m; ++row) out[row] = xch[row];
                }

                steps_before = thinning;
            }

            #pragma omp single
            { seed_ptr[chain] = rng.save(); }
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
    const int rng_mode  = static_cast<int>(params.gpu_rng);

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
                use_device_addr(cols_ptr, norms_ptr, offs_ptr, tab_ptr, perm_ptr, x_ptr, r_ptr, seed_ptr, out_ptr)
            {
                if (rng_mode == 0) {
                    gibbs_gpu_multi_impl<PhiloxRNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        perm_ptr,
                        x_ptr, r_ptr, seed_ptr, out_ptr
                    );
                } else if (rng_mode == 1) {
                    gibbs_gpu_multi_impl<Xoshiro256ppRNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        perm_ptr,
                        x_ptr, r_ptr, seed_ptr, out_ptr
                    );
                } else {
                    gibbs_gpu_multi_impl<PCG32RNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        perm_ptr,
                        x_ptr, r_ptr, seed_ptr, out_ptr
                    );
                }
            }
        } else {
            // with samples + uniform/cyclic
            #pragma omp target data \
                map(to: cols_ptr[0:NM], norms_ptr[0:n], offs_ptr[0:L], tab_ptr[0:NT]) \
                map(tofrom: x_ptr[0:NC], r_ptr[0:NC], seed_ptr[0:num_chains]) \
                map(from: out_ptr[0:OUT]) \
                use_device_addr(cols_ptr, norms_ptr, offs_ptr, tab_ptr, x_ptr, r_ptr, seed_ptr, out_ptr)
            {
                if (rng_mode == 0) {
                    gibbs_gpu_multi_impl<PhiloxRNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        nullptr,
                        x_ptr, r_ptr, seed_ptr, out_ptr
                    );
                } else if (rng_mode == 1) {
                    gibbs_gpu_multi_impl<Xoshiro256ppRNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        nullptr,
                        x_ptr, r_ptr, seed_ptr, out_ptr
                    );
                } else {
                    gibbs_gpu_multi_impl<PCG32RNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        nullptr,
                        x_ptr, r_ptr, seed_ptr, out_ptr
                    );
                }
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
                use_device_addr(cols_ptr, norms_ptr, offs_ptr, tab_ptr, perm_ptr, x_ptr, r_ptr, seed_ptr)
            {
                if (rng_mode == 0) {
                    gibbs_gpu_multi_impl<PhiloxRNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        perm_ptr,
                        x_ptr, r_ptr, seed_ptr, nullptr
                    );
                } else if (rng_mode == 1) {
                    gibbs_gpu_multi_impl<Xoshiro256ppRNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        perm_ptr,
                        x_ptr, r_ptr, seed_ptr, nullptr
                    );
                } else {
                    gibbs_gpu_multi_impl<PCG32RNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        perm_ptr,
                        x_ptr, r_ptr, seed_ptr, nullptr
                    );
                }
            }
        } else {
            // no samples + uniform/cyclic
            #pragma omp target data \
                map(to: cols_ptr[0:NM], norms_ptr[0:n], offs_ptr[0:L], tab_ptr[0:NT]) \
                map(tofrom: x_ptr[0:NC], r_ptr[0:NC], seed_ptr[0:num_chains]) \
                use_device_addr(cols_ptr, norms_ptr, offs_ptr, tab_ptr, x_ptr, r_ptr, seed_ptr)
            {
                if (rng_mode == 0) {
                    gibbs_gpu_multi_impl<PhiloxRNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        nullptr,
                        x_ptr, r_ptr, seed_ptr, nullptr
                    );
                } else if (rng_mode == 1) {
                    gibbs_gpu_multi_impl<Xoshiro256ppRNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        nullptr,
                        x_ptr, r_ptr, seed_ptr, nullptr
                    );
                } else {
                    gibbs_gpu_multi_impl<PCG32RNG>(
                        num_chains, num_samples, params.tau, thinning, scan_mode,
                        m, n, pc.r, L,
                        cols_ptr, norms_ptr, offs_ptr, tab_ptr,
                        nullptr,
                        x_ptr, r_ptr, seed_ptr, nullptr
                    );
                }
            }
        }
    }
}
