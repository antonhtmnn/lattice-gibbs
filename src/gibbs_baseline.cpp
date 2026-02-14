#include <vector>
#include <random>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <fstream>
#include <algorithm>

#include "../include/gibbs_samplers.hpp"

using std::vector;

// --------------------------- Utilities ---------------------------

static double dot(const vector<double>& a, const vector<double>& b) {
    double s = 0.0;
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

struct ScanScheduler {
    int n;
    ScanStrategy strat;
    std::uniform_int_distribution<int> unif;
    int cyclic_pos = 0;
    std::vector<int> perm;
    int perm_pos = 0;

    ScanScheduler(int n_, ScanStrategy s)
        : n(n_), strat(s), unif(0, n_ - 1) 
    {
        if (n <= 0) throw std::runtime_error("ScanScheduler: n must be positive");
        if (strat == ScanStrategy::RandomPermutation) {
            perm.resize(n);
            std::iota(perm.begin(), perm.end(), 0);
            perm_pos = 0; // triggers shuffle at first use
        }
    }

    inline int next(std::mt19937_64& rng) {
        switch (strat) {
            case ScanStrategy::UniformRandom: {
                return unif(rng);
            }

            case ScanStrategy::Cyclic: {
                int i = cyclic_pos;
                cyclic_pos++;
                if (cyclic_pos == n) cyclic_pos = 0;
                return i;
            }

            case ScanStrategy::RandomPermutation: {
                // shuffle at start of each sweep
                if (perm_pos == 0) {
                    std::shuffle(perm.begin(), perm.end(), rng);
                }
                int i = perm[perm_pos++];
                if (perm_pos == n) perm_pos = 0;
                return i;
            }

            default:
                return unif(rng);
        }
    }
};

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
    for (int i = 0; i < pc.n; ++i) {
        for (int row = 0; row < pc.m; ++row) {
            pc.cols[i][row] = B[row][i];
        }
    }

    // norms^2
    pc.norms2.assign(pc.n, 0.0);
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

    for (int i = 0; i < pc.n; ++i) {
        double bi2 = pc.norms2[i];

        for (int j = 0; j < r; ++j) {
            double shift = static_cast<double>(j) / static_cast<double>(r);

            // unnormalized weights
            double sumw = 0.0;
            for (size_t k = 0; k < pc.offsets.size(); ++k) {
                double t = static_cast<double>(pc.offsets[k]);
                double ex = -0.5 * (t - shift) * (t - shift) * (bi2 / (sigma * sigma));
                double w = std::exp(ex);
                pc.tables[i][j][k] = w;
                sumw += w;
            }

            // normalize
            if (sumw > 0.0) {
                for (size_t k = 0; k < pc.offsets.size(); ++k) {
                    pc.tables[i][j][k] /= sumw;
                }
            }
        }
    }

    return pc;
}

// --------------------------- Sampler ---------------------------

static void gibbs_sampler(
    const Precomp& pc,
    const vector<double>& c,
    vector<double>& x,
    int tau,
    int num_samples,
    int thinning,
    ScanStrategy scan,
    std::mt19937_64& rng,
    vector<vector<double>>* samples_out
) {
    if (tau < 0) throw std::runtime_error("tau must be >= 0");
    if (num_samples <= 0) return;
    if (thinning <= 0) throw std::runtime_error("thinning must be positive");

    const int m = pc.m;
    const int n = pc.n;
    vector<double> c_minus_x(m);
    ScanScheduler scheduler(n, scan);

    auto one_gibbs_step = [&]() {
        int i = scheduler.next(rng);

        const vector<double>& bi = pc.cols[i];
        double bi2 = pc.norms2[i];

        // d = ((c - x) * b_i) / (b_i * b_i)
        for (int t = 0; t < m; ++t) c_minus_x[t] = c[t] - x[t];
        double d = dot(c_minus_x, bi) / bi2;
        
        double floor_d = std::floor(d);
        double k = d - floor_d;

        // j* = argmin_j |k - j/r| for j=0,...,r-1
        int j_star = 0;
        double best = std::numeric_limits<double>::infinity();
        for (int j = 0; j < pc.r; ++j) {
            double cand = std::fabs(k - (static_cast<double>(j) / static_cast<double>(pc.r)));
            if (cand < best) { best = cand; j_star = j; }
        }

        // Sample offset t from table[i][j_star]
        int idx = sample_from_probabilities(pc.tables[i][j_star], rng);
        int t_off = pc.offsets[idx];

        // x <- x + (floor(d) + t) * b_i
        double delta = floor_d + static_cast<double>(t_off);
        if (delta != 0.0) {
            for (int row = 0; row < m; ++row) x[row] += delta * bi[row];
        }
    };

    // 1) Burn-in once
    for (int step = 0; step < tau; ++step) {
        one_gibbs_step();
    }

    // 2) Collect samples: first immediately after burn-in, then every "thinning" steps
    if (samples_out) samples_out->push_back(x);
    for (int s = 1; s < num_samples; ++s) {
        for (int t = 0; t < thinning; ++t) {
            one_gibbs_step();
        }
        if (samples_out) samples_out->push_back(x);
    }
}

// --------------------------- Wrapper ---------------------------

void run_gibbs_baseline(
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
        throw std::runtime_error("Dimension mismatch in run_gibbs_baseline");
    }

    const int num_chains  = std::max(1, params.num_chains);
    const int num_samples = std::max(1, params.num_samples);

    // Prepare storage
    if (samples_out) {
        samples_out->clear();
        samples_out->reserve(static_cast<std::size_t>(num_chains) *
                             static_cast<std::size_t>(num_samples));
    }

    // Precompute
    const Precomp pc = precompute(B, params.sigma, params.tail_B, params.r);

    for (int chain = 0; chain < num_chains; ++chain) {
        std::vector<double> x = x0;

        // Independent RNG per chain: seed from master RNG
        std::mt19937_64 chain_rng(rng());

        gibbs_sampler(
            pc,
            c,
            x,
            params.tau,
            num_samples,
            params.thinning,
            params.scan,
            chain_rng,
            samples_out
        );
    }
}
