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
#include <string>
#include <sstream>
#include <cctype>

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

// static Precomp precompute(const vector<vector<double>>& B, double sigma, int tail_B, int r) {
//     if (tail_B % 2 != 0) {
//         throw std::runtime_error("tail_B must be even");
//     }

//     Precomp pc;
//     pc.m = static_cast<int>(B.size());
//     pc.n = static_cast<int>(B[0].size());
//     pc.r = r;
//     pc.tail_B = tail_B;
//     pc.sigma = sigma;

//     // columns b_i
//     pc.cols.assign(pc.n, vector<double>(pc.m, 0.0));
//     #pragma omp parallel for schedule(static)
//     for (int i = 0; i < pc.n; ++i) {
//         for (int row = 0; row < pc.m; ++row) {
//             pc.cols[i][row] = B[row][i];
//         }
//     }

//     // norms^2
//     pc.norms2.assign(pc.n, 0.0);
//     #pragma omp parallel for schedule(static)
//     for (int i = 0; i < pc.n; ++i) {
//         pc.norms2[i] = dot(pc.cols[i], pc.cols[i]);
//     }

//     // offsets: -B/2, ..., +B/2
//     int half = tail_B / 2;
//     pc.offsets.resize(tail_B + 1);
//     for (int k = 0; k <= tail_B; ++k) {
//         pc.offsets[k] = -half + k;
//     }

//     // probability tables
//     pc.tables.assign(pc.n, vector<vector<double>>(r, vector<double>(pc.offsets.size(), 0.0)));

//     #pragma omp parallel for collapse(2) schedule(static)
//     for (int i = 0; i < pc.n; ++i) {
//         for (int j = 0; j < r; ++j) {
//             double bi2 = pc.norms2[i];
//             double shift = static_cast<double>(j) / static_cast<double>(r);

//             // unnormalized weights
//             double sumw = 0.0;
//             #pragma omp simd reduction(+:sumw)
//             for (size_t k = 0; k < pc.offsets.size(); ++k) {
//                 double t = static_cast<double>(pc.offsets[k]);
//                 double ex = -0.5 * (t - shift) * (t - shift) * (bi2 / (sigma * sigma));
//                 double w = std::exp(ex);
//                 pc.tables[i][j][k] = w;
//                 sumw += w;
//             }

//             // normalize
//             if (sumw > 0.0) {
//                 #pragma omp simd
//                 for (size_t k = 0; k < pc.offsets.size(); ++k) {
//                     pc.tables[i][j][k] /= sumw;
//                 }
//             }
//         }
//     }

//     return pc;
// }

static Precomp precompute(const std::vector<std::vector<double>>& B,
                          double sigma,
                          int tail_B,
                          int r)
{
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
    pc.cols.assign(pc.n, std::vector<double>(pc.m, 0.0));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < pc.n; ++i) {
        for (int row = 0; row < pc.m; ++row) {
            pc.cols[i][row] = B[row][i];
        }
    }

    // norms^2 = ||b_i||^2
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

    // probability tables: tables[i][j][k]
    pc.tables.assign(
        pc.n,
        std::vector<std::vector<double>>(
            r, std::vector<double>(pc.offsets.size(), 0.0)
        )
    );

    const double inv_sigma2 = 1.0 / (sigma * sigma);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < pc.n; ++i) {
        for (int j = 0; j < r; ++j) {
            const double bi2 = pc.norms2[i];
            const double shift = static_cast<double>(j) / static_cast<double>(r);

            // Handle degenerate basis vector defensively
            if (!(bi2 > 0.0) || !std::isfinite(bi2)) {
                // fallback: uniform or delta at 0 (here: uniform)
                const double val = 1.0 / static_cast<double>(pc.offsets.size());
                for (std::size_t k = 0; k < pc.offsets.size(); ++k) {
                    pc.tables[i][j][k] = val;
                }
                continue;
            }

            const double factor = 0.5 * bi2 * inv_sigma2;

            // First pass: compute log-weights ex_k and track max exponent
            double max_ex = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < pc.offsets.size(); ++k) {
                const double t = static_cast<double>(pc.offsets[k]);
                const double diff = t - shift;
                const double ex = -factor * diff * diff;  // log weight

                pc.tables[i][j][k] = ex;  // temporarily store log-weight

                if (ex > max_ex) {
                    max_ex = ex;
                }
            }

            // Second pass: exponentiate shifted exponents and accumulate sum
            double sumw = 0.0;
            for (std::size_t k = 0; k < pc.offsets.size(); ++k) {
                const double ex = pc.tables[i][j][k];
                // ex - max_ex <= 0, so exp(...) in [0,1]
                const double w = std::exp(ex - max_ex);
                pc.tables[i][j][k] = w;
                sumw += w;
            }

            // If sumw is non-positive or NaN/inf, we had catastrophic issues.
            // Fallback: put all mass at the nearest offset to 'shift'.
            if (!(sumw > 0.0) || !std::isfinite(sumw)) {
                // find k* minimizing (offset - shift)^2
                std::size_t best_k = 0;
                double best_dist2 = std::numeric_limits<double>::infinity();
                for (std::size_t k = 0; k < pc.offsets.size(); ++k) {
                    const double t = static_cast<double>(pc.offsets[k]);
                    const double diff = t - shift;
                    const double dist2 = diff * diff;
                    if (dist2 < best_dist2) {
                        best_dist2 = dist2;
                        best_k = k;
                    }
                }
                // delta distribution at best_k
                for (std::size_t k = 0; k < pc.offsets.size(); ++k) {
                    pc.tables[i][j][k] = 0.0;
                }
                pc.tables[i][j][best_k] = 1.0;
            } else {
                // Normalise to get probabilities
                for (std::size_t k = 0; k < pc.offsets.size(); ++k) {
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

// --------------------------- SVP-challenge helpers ---------------------------

static std::vector<std::vector<double>>
read_challenge_basis(const std::string& filename) {
    std::ifstream in(filename);
    if (!in) {
        throw std::runtime_error("Could not open basis file '" + filename + "'");
    }

    std::vector<std::vector<double>> row_basis; // Zeilen = Basisvektoren
    std::string line;

    while (std::getline(in, line)) {
        // Klammern entfernen
        for (char& ch : line) {
            if (ch == '[' || ch == ']') {
                ch = ' ';
            }
        }

        // Zahlen aus der Zeile ziehen
        std::istringstream iss(line);
        double val;
        std::vector<double> row;
        while (iss >> val) {
            row.push_back(val);
        }

        if (!row.empty()) {
            row_basis.push_back(std::move(row));
        }
    }

    if (row_basis.empty()) {
        throw std::runtime_error(
            "Basis file '" + filename + "' did not contain any numeric rows");
    }

    const std::size_t n_basis = row_basis.size();     // Anzahl Basisvektoren
    const std::size_t dim     = row_basis[0].size();  // Dimension

    // Konsistenzcheck: alle Zeilen gleich lang
    for (std::size_t i = 1; i < n_basis; ++i) {
        if (row_basis[i].size() != dim) {
            throw std::runtime_error(
                "Inconsistent row length in basis file '" + filename + "'");
        }
    }

    if (n_basis != dim) {
        std::cerr << "Warning: basis matrix is not square (" << n_basis
                  << " x " << dim << "). Code assumes full-rank n = m.\n";
    }

    // Jetzt in das interne Format B[dim][basis] überführen:
    // Zeilen = Koordinaten, Spalten = Basisvektoren
    std::vector<std::vector<double>> B(dim, std::vector<double>(n_basis));
    for (std::size_t b = 0; b < n_basis; ++b) {       // Basisindex
        for (std::size_t d = 0; d < dim; ++d) {       // Koordinatenindex
            B[d][b] = row_basis[b][d];
        }
    }

    return B;
}

static double squared_norm(const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) {
        s += v * v;
    }
    return s;
}

#include <cmath>
#include <algorithm>

double choose_sigma_for_basis(const std::vector<std::vector<double>>& B,
                              double target_E = 3.0)
{
    const int m = static_cast<int>(B.size());
    const int n = static_cast<int>(B[0].size());

    // compute column norms^2 (like in precompute)
    std::vector<double> norms2(n, 0.0);
    for (int j = 0; j < n; ++j) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) {
            s += B[i][j] * B[i][j];
        }
        norms2[j] = s;
    }

    double avg_norm2 = 0.0;
    for (double v : norms2) {
        avg_norm2 += v;
    }
    avg_norm2 /= norms2.size();

    // We want E = π * ||b_i||^2 / σ^2 ≈ target_E for a unit step
    // => σ ≈ sqrt(π * avg_norm2 / target_E)
    double sigma = std::sqrt(M_PI * avg_norm2 / target_E);
    return sigma;
}

// --------------------------- Gibbs step with precomputation ---------------------------

static std::vector<double> gibbs_step(
    const Precomp& pc,
    const std::vector<double>& c,
    const std::vector<double>& x0,
    int tau,
    std::mt19937_64& rng
) {
    const int m = pc.m;
    const int n = pc.n;

    std::vector<double> x = x0; // current lattice point in R^m

    std::uniform_int_distribution<int> pick_coord(0, n - 1);

    for (int step = 0; step < tau; ++step) {
        int i = pick_coord(rng); // choose coordinate

        const std::vector<double>& bi = pc.cols[i];
        double bi2 = pc.norms2[i];

        // d = ((c - x) * b_i) / (b_i * b_i)
        std::vector<double> c_minus_x(m);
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
        const int r = pc.r;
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

// --------------------------- Sieve helpers ---------------------------

struct Sample {
    std::vector<double> v;
    double norm2;
};

bool approx_equal_vec(const std::vector<double>& a,
                      const std::vector<double>& b,
                      double tol = 1e-8)
{
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(a[i] - b[i]) > tol) return false;
    }
    return true;
}

bool list_contains_vec(const std::vector<Sample>& L,
                       const std::vector<double>& v,
                       double tol = 1e-8)
{
    for (const auto& s : L) {
        if (approx_equal_vec(s.v, v, tol)) return true;
    }
    return false;
}

// Very simple lattice sieve in the spirit of Algorithm 1:
//   - L is the current list of vectors
//   - we iterate over all pairs v,w in L
//   - if u = v-w is new and shorter than the longest element,
//     we replace the longest element by u.
// We do a small, fixed number of rounds to avoid O(N^3) insanity.
void simple_sieve(std::vector<Sample>& L,
                  int max_rounds = 2,
                  double radius_R = -1.0)
{
    if (L.empty()) return;

    const double zero_tol = 1e-12;
    const double eq_tol   = 1e-8;
    int rounds = 0;

    while (true) {
        bool changed = false;
        ++rounds;

        // compute current max norm^2 in L
        double max_norm2 = 0.0;
        for (const auto& s : L) {
            if (s.norm2 > max_norm2) max_norm2 = s.norm2;
        }

        // optional radius stopping condition: if all vectors are already
        // inside radius_R (if given), we stop.
        if (radius_R > 0.0 && std::sqrt(max_norm2) <= radius_R) {
            break;
        }

        const std::size_t n = L.size();
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                const auto& v = L[i].v;
                const auto& w = L[j].v;

                std::vector<double> u(v.size());
                for (std::size_t k = 0; k < v.size(); ++k) {
                    u[k] = v[k] - w[k];
                }
                double norm2_u = squared_norm(u);
                if (norm2_u <= zero_tol) continue;

                if (list_contains_vec(L, u, eq_tol)) continue;

                // find index of longest vector in L
                std::size_t idx_max = 0;
                double cur_max = L[0].norm2;
                for (std::size_t t = 1; t < n; ++t) {
                    if (L[t].norm2 > cur_max) {
                        cur_max  = L[t].norm2;
                        idx_max = t;
                    }
                }

                if (norm2_u < cur_max) {
                    L[idx_max].v.swap(u);
                    L[idx_max].norm2 = norm2_u;
                    changed = true;
                }
            }
        }

        if (!changed) break;
        if (max_rounds > 0 && rounds >= max_rounds) break;
    }
}

// --------------------------- Main program ---------------------------

int main(int argc, char** argv)
{
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <basis_txt> <sigma> <num_samples_per_chain> <num_chains> "
                     "[max_list_size_for_sieve]\n";
        return 1;
    }

    const std::string basis_path = argv[1];
    const double sigma = std::stod(argv[2]);
    const int num_samples_per_chain = std::stoi(argv[3]);
    const int num_chains = std::stoi(argv[4]);

    // max size of the list L used in the sieve
    // (to avoid O(N^2) with N = millions)
    std::size_t max_list_size = 5000;
    if (argc >= 6) {
        max_list_size = static_cast<std::size_t>(std::stoll(argv[5]));
    }

    // Your usual constants
    const int tail_B = 32;
    const int r      = 32;
    const int tau    = 128;
    const unsigned long base_seed = 123456789ULL;

    // Load basis exactly as before
    auto B = read_challenge_basis(basis_path);  // <-- use your existing loader
    const int m = static_cast<int>(B.size());
    const int n = static_cast<int>(B[0].size());

    std::cerr << "Loaded basis " << m << "x" << n << " from " << basis_path << "\n";
    std::cerr << "sigma=" << sigma
              << ", num_samples_per_chain=" << num_samples_per_chain
              << ", num_chains=" << num_chains
              << ", max_list_size_for_sieve=" << max_list_size << "\n";

    // Center and initial point (as before)
    std::vector<double> c(m, 0.0);
    std::vector<double> x0(m, 0.0);

    // Precomputation shared by all chains
    Precomp pc = precompute(B, sigma, tail_B, r);

    // Collect non-zero samples
    std::vector<Sample> all_samples;
    all_samples.reserve(
        static_cast<std::size_t>(num_chains) *
        static_cast<std::size_t>(num_samples_per_chain)
    );

    for (int chain = 0; chain < num_chains; ++chain) {
        std::cerr << "Running chain " << (chain + 1)
                  << " / " << num_chains << "..." << std::endl;

        std::mt19937_64 rng(base_seed + static_cast<unsigned long>(chain));
        std::vector<double> x = x0;

        for (int s = 0; s < num_samples_per_chain; ++s) {
            x = gibbs_step(pc, c, x, tau, rng);

            double n2 = squared_norm(x);
            if (n2 > 1e-12) {
                all_samples.push_back(Sample{ x, n2 });
            }
        }
    }

    std::cerr << "Collected " << all_samples.size()
              << " non-zero samples in total.\n";

    if (all_samples.empty()) {
        std::cout << "No non-zero samples collected; nothing to sieve.\n";
        return 0;
    }

    // Build initial list L for the sieve.
    // If we have more than max_list_size samples, we downsample randomly.
    std::vector<Sample> L;
    if (all_samples.size() <= max_list_size) {
        L = all_samples;
    } else {
        std::cerr << "Downsampling to " << max_list_size
                  << " samples for sieving (O(N^2) algorithm).\n";

        std::mt19937_64 rng_select(987654321ULL);
        std::uniform_int_distribution<std::size_t> dist(
            0, all_samples.size() - 1
        );

        L.reserve(max_list_size);
        for (std::size_t i = 0; i < max_list_size; ++i) {
            L.push_back(all_samples[dist(rng_select)]);
        }
    }

    // Run a few rounds of simple lattice sieving
    std::cerr << "Running simple sieve on list of size " << L.size() << "...\n";
    simple_sieve(L, /*max_rounds=*/2, /*radius_R=*/-1.0);

    // Find the shortest vector in L
    auto it_best = std::min_element(
        L.begin(), L.end(),
        [](const Sample& a, const Sample& b) {
            return a.norm2 < b.norm2;
        }
    );

    std::cout << std::setprecision(17);
    std::cout << "After sieving, best vector among list of size "
              << L.size() << ":\n";

    std::cout << "[";
    for (int i = 0; i < m; ++i) {
        if (i) std::cout << ' ';
        std::cout << it_best->v[i];
    }
    std::cout << "]\n";
    std::cout << "Euclidean norm: " << std::sqrt(it_best->norm2) << "\n";

    return 0;
}
