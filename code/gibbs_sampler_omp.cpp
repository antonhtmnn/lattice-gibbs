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
    int m = static_cast<int>(B.size());
    int n = static_cast<int>(B[0].size());

    Precomp pc = precompute(B, sigma, tail_B, r);

    vector<double> x = x0; // current lattice point in R^m

    std::uniform_int_distribution<int> pick_coord(0, n - 1);

    for (int step = 0; step < tau; ++step) {
        int i = pick_coord(rng); // choose coordinate

        const vector<double>& bi = pc.cols[i];
        double bi2 = pc.norms2[i];

        // d = ((c - x) * b_i) / (b_i * b_i)
        vector<double> c_minus_x(m);
        #pragma omp simd
        for (int t = 0; t < m; ++t) {
            c_minus_x[t] = c[t] - x[t];
        }
        double d = dot(c_minus_x, bi) / bi2;

        double floor_d = std::floor(d);
        double k = d - floor_d;

        // j* = argmin_j |k - j/r| für j=0,...,r-1
        int j_star = 0;
        double best = std::numeric_limits<double>::infinity();
        for (int j = 0; j < r; ++j) {
            double cand = std::fabs(k - (static_cast<double>(j) / static_cast<double>(r)));
            if (cand < best) {
                best = cand;
                j_star = j;
            }
        }

        // sample offset t from table[i][j_star]
        int idx = sample_from_probabilities(pc.tables[i][j_star], rng);
        int t_off = pc.offsets[idx];

        // x <- x + (floor(d) + t) * b_i
        double delta = floor_d + static_cast<double>(t_off);
        if (delta != 0.0) {
            #pragma omp simd
            for (int row = 0; row < m; ++row) {
                x[row] += delta * bi[row];
            }
        }
    }

    return x;
}

// --------------------------- CLI ---------------------------
// Usage (two modes):
//   1) gibbs_sampler_omp m n sigma r tail_B tau num seed B_flat(m*n, row-major) c(m) x0(m)
//   2) gibbs_sampler_omp m n sigma r tail_B tau num seed data.txt
//      where data.txt contains: B_flat (m*n doubles), then c (m), then x0 (m)
//
// Output: 'num' lines; each line has 'm' doubles (lattice point after each block of 'tau' steps)

int main(int argc, char** argv) {
    if (argc < 9) {
        std::cerr << "Usage: " << argv[0]
                  << " m n sigma r tail_B tau num seed "
                  << "[B_flat(m*n) c(m) x0(m) ... | data.txt]\n";
        return 1;
    }

    int argi = 1;

    const int m = std::stoi(argv[argi++]);
    const int n = std::stoi(argv[argi++]);
    const double sigma = std::stod(argv[argi++]);
    const int r = std::stoi(argv[argi++]);
    const int tail_B = std::stoi(argv[argi++]);
    const int tau = std::stoi(argv[argi++]);
    const int num = std::stoi(argv[argi++]);
    const unsigned long long seed = std::stoull(argv[argi++]);

    // Either exactly one file (argc == 10) OR the long numeric list (argc == 9 + expected_tail)
    const int expected_tail = m * n + m + m; // B_flat + c + x0
    const bool use_file = (argc == 10);

    std::ifstream fin;
    if (use_file) {
        fin.open(argv[argi++]);
        if (!fin) {
            std::cerr << "Failed to open input file.\n";
            return 3;
        }
    } else if (argc != 9 + expected_tail) {
        std::cerr << "Expected " << expected_tail
                  << " trailing numeric args (B_flat, c, x0) or a single data file, got "
                  << (argc - 9) << "\n";
        return 2;
    }

    // Read B in row-major
    vector<vector<double>> B(m, vector<double>(n, 0.0));
    if (use_file) {
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                if (!(fin >> B[row][col])) {
                    std::cerr << "Bad file format while reading B.\n";
                    return 4;
                }
            }
        }
    } else {
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                B[row][col] = std::stod(argv[argi++]);
            }
        }
    }

    // Read c and x0
    vector<double> c(m, 0.0);
    vector<double> x(m, 0.0);

    if (use_file) {
        for (int i = 0; i < m; ++i) {
            if (!(fin >> c[i])) {
                std::cerr << "Bad file format while reading c.\n";
                return 5;
            }
        }
        for (int i = 0; i < m; ++i) {
            if (!(fin >> x[i])) {
                std::cerr << "Bad file format while reading x0.\n";
                return 6;
            }
        }
    } else {
        for (int i = 0; i < m; ++i) c[i] = std::stod(argv[argi++]);
        for (int i = 0; i < m; ++i) x[i] = std::stod(argv[argi++]);
    }

    std::mt19937_64 rng(seed);

    std::cout.setf(std::ios::fixed);
    std::cout << std::setprecision(17);

    for (int s = 0; s < num; ++s) {
        vector<double> x_new = gibbs_sampler(B, sigma, c, x, tau, tail_B, r, rng);
        x = x_new;

        for (int i = 0; i < m; ++i) {
            if (i > 0) std::cout << ' ';
            std::cout << x[i];
        }
        std::cout << '\n';
    }

    return 0;
}
