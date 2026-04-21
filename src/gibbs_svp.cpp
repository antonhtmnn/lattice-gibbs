// SVP search driver: repeatedly calls the Gibbs sampler and tracks the
// shortest non-zero lattice vector found. Stops when ||v|| < bound or
// a wall-clock / sample budget is exhausted.
//
// Uses the same sampler API as gibbs_cli.cpp (run_gibbs_omp_gpu etc.).
// Streams newline-delimited JSON events on stdout so a driving Python
// notebook can ingest them live.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
#include <stdexcept>

#include "../include/gibbs_samplers.hpp"

using Matrix  = std::vector<std::vector<double>>;
using Vector  = std::vector<double>;
using Samples = std::vector<Vector>;

// ---------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------

struct Args {
    std::string basis_path;
    std::string sampler_name = "omp_gpu";        // baseline | omp_cpu | omp_gpu
    double sigma    = 1.0;
    int    r        = 1;
    int    tail_B   = 32;
    int    tau      = 0;                          // burn-in sweeps
    std::string scan    = "randperm";
    std::string gpu_rng = "philox";
    int    thinning = 1;
    unsigned long long seed = 42;

    double bound         = 0.0;
    long long max_samples = -1;
    double max_seconds   = -1.0;
    int    batch         = 4096;                  // stored samples per call
    int    num_chains    = 1;

    std::string log_csv;
    std::string short_vectors_csv;
    long long   progress_every = 50'000LL;
};

static void usage(const char* prog) {
    std::cerr
      << "Usage: " << prog << " [options]\n"
      << "  --basis <file>            basis file (rows = basis vectors)\n"
      << "  --sampler baseline|omp_cpu|omp_gpu\n"
      << "  --sigma <float>\n"
      << "  --r <int> --tail_B <int>  sampler discretization parameters\n"
      << "  --tau <int>               burn-in sweeps\n"
      << "  --scan uniform|cyclic|randperm\n"
      << "  --thinning <int>\n"
      << "  --gpu_rng philox|xoshiro|pcg\n"
      << "  --seed <uint64>\n"
      << "  --bound <float>           target norm; STOP when ||v|| < bound\n"
      << "  --max_samples <long>      global sample cap (-1 = unlimited)\n"
      << "  --max_seconds <float>     wall-clock cap (-1 = unlimited)\n"
      << "  --batch <int>             stored samples per sampler call\n"
      << "  --num_chains <int>\n"
      << "  --log_csv <path>          streamed progress CSV\n"
      << "  --short_vectors_csv <path> every new best vector written here\n"
      << "  --progress_every <long>   stdout heartbeat cadence (samples)\n";
}

static bool parse_args(int argc, char** argv, Args& a) {
    auto need = [&](int& i) -> const char* {
        if (i + 1 >= argc) {
            std::cerr << "Missing value for " << argv[i] << "\n";
            std::exit(2);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if      (k == "--basis")             a.basis_path         = need(i);
        else if (k == "--sampler")           a.sampler_name       = need(i);
        else if (k == "--sigma")             a.sigma              = std::atof(need(i));
        else if (k == "--r")                 a.r                  = std::atoi(need(i));
        else if (k == "--tail_B")            a.tail_B             = std::atoi(need(i));
        else if (k == "--tau")               a.tau                = std::atoi(need(i));
        else if (k == "--scan")              a.scan               = need(i);
        else if (k == "--thinning")          a.thinning           = std::atoi(need(i));
        else if (k == "--gpu_rng")           a.gpu_rng            = need(i);
        else if (k == "--seed")              a.seed               = std::strtoull(need(i), nullptr, 10);
        else if (k == "--bound")             a.bound              = std::atof(need(i));
        else if (k == "--max_samples")       a.max_samples        = std::atoll(need(i));
        else if (k == "--max_seconds")       a.max_seconds        = std::atof(need(i));
        else if (k == "--batch")             a.batch              = std::atoi(need(i));
        else if (k == "--num_chains")        a.num_chains         = std::atoi(need(i));
        else if (k == "--log_csv")           a.log_csv            = need(i);
        else if (k == "--short_vectors_csv") a.short_vectors_csv  = need(i);
        else if (k == "--progress_every")    a.progress_every     = std::atoll(need(i));
        else if (k == "-h" || k == "--help") { usage(argv[0]); std::exit(0); }
        else { std::cerr << "Unknown arg: " << k << "\n"; return false; }
    }
    if (a.basis_path.empty() || a.bound <= 0.0) {
        std::cerr << "--basis and --bound are required\n";
        return false;
    }
    return true;
}

static ScanStrategy parse_scan(const std::string& s) {
    if (s == "uniform")  return ScanStrategy::UniformRandom;
    if (s == "cyclic")   return ScanStrategy::Cyclic;
    if (s == "randperm") return ScanStrategy::RandomPermutation;
    throw std::runtime_error("Unknown scan: " + s);
}

static GpuRng parse_gpu_rng(const std::string& s) {
    if (s == "philox")  return GpuRng::Philox;
    if (s == "xoshiro") return GpuRng::Xoshiro256pp;
    if (s == "pcg")     return GpuRng::PCG32;
    throw std::runtime_error("Unknown gpu_rng: " + s);
}

// Pick sampler function pointer matching gibbs_cli.cpp
using SamplerFn = void (*)(
    const Matrix&, const Vector&, Vector&,
    const GibbsParams&, std::mt19937_64&, Samples*);

static SamplerFn pick_sampler(const std::string& name) {
    if (name == "baseline") return &run_gibbs_baseline;
    if (name == "omp_cpu")  return &run_gibbs_omp_cpu;
    if (name == "omp_gpu")  return &run_gibbs_omp_gpu;
    throw std::runtime_error("Unknown sampler: " + name);
}

// ---------------------------------------------------------------------------
// Basis I/O
//
// Expected format: whitespace-separated integers, one row per line.
// Rows are basis vectors (as in TU Darmstadt challenge files).
// Returns two things:
//   - B_rows[i][j]: row i, col j (rows = basis vectors; used internally)
//   - B_cols      : same matrix but indexed as columns = basis vectors,
//                   which is the convention gibbs_omp_gpu.cpp expects
// ---------------------------------------------------------------------------

static bool load_basis(const std::string& path, Matrix& B_cols, int& n_out) {
    std::ifstream f(path);
    if (!f) { std::cerr << "Cannot open " << path << "\n"; return false; }

    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(f, line)) {
        for (char& c : line) if (c == '[' || c == ']') c = ' ';
        std::stringstream ss(line);
        std::vector<double> row;
        double v;
        while (ss >> v) row.push_back(v);
        if (!row.empty()) rows.push_back(std::move(row));
    }
    if (rows.empty()) { std::cerr << "Empty basis file\n"; return false; }
    int n = (int)rows.size();
    for (auto& r : rows) if ((int)r.size() != n) {
        std::cerr << "Basis not square\n";
        return false;
    }
    // Store as columns = basis vectors: B_cols[i][j] = rows[j][i]
    B_cols.assign(n, Vector(n, 0.0));
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            B_cols[i][j] = rows[j][i];
    n_out = n;
    return true;
}

// ---------------------------------------------------------------------------
// Inverse basis (for z-space hashing)
// ---------------------------------------------------------------------------

static bool invert_basis(const Matrix& B, Matrix& Binv) {
    const int n = (int)B.size();
    // Augmented matrix [B | I] in row-major flat storage
    std::vector<double> M((size_t)n * 2 * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            M[(size_t)i * 2 * n + j] = B[i][j];
    for (int i = 0; i < n; ++i)
        M[(size_t)i * 2 * n + n + i] = 1.0;

    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::abs(M[(size_t)col * 2 * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::abs(M[(size_t)r * 2 * n + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-14) return false;
        if (piv != col) {
            for (int j = 0; j < 2 * n; ++j)
                std::swap(M[(size_t)col * 2 * n + j],
                          M[(size_t)piv * 2 * n + j]);
        }
        double inv_d = 1.0 / M[(size_t)col * 2 * n + col];
        for (int j = 0; j < 2 * n; ++j)
            M[(size_t)col * 2 * n + j] *= inv_d;
        for (int r = 0; r < n; ++r) if (r != col) {
            double f = M[(size_t)r * 2 * n + col];
            if (f == 0.0) continue;
            for (int j = 0; j < 2 * n; ++j)
                M[(size_t)r * 2 * n + j] -= f * M[(size_t)col * 2 * n + j];
        }
    }

    Binv.assign(n, Vector(n, 0.0));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            Binv[i][j] = M[(size_t)i * 2 * n + n + j];
    return true;
}

// ---------------------------------------------------------------------------
// Hashing of integer coefficient vectors (z-space)
// ---------------------------------------------------------------------------

struct ZHasher {
    size_t operator()(const std::vector<int32_t>& v) const noexcept {
        size_t h = 1469598103934665603ull;
        for (int32_t x : v) {
            uint32_t u = (uint32_t)x;
            h ^= u;
            h *= 1099511628211ull;
        }
        return h;
    }
};

// ---------------------------------------------------------------------------
// JSON event emission
// ---------------------------------------------------------------------------

static std::string jn(double x)  { std::ostringstream o; o.precision(12); o << x; return o.str(); }
static std::string jn(long long x){ return std::to_string(x); }
static std::string jn(long x)    { return std::to_string(x); }
static std::string jn(int  x)    { return std::to_string(x); }
static std::string jstr(const std::string& s) { return "\"" + s + "\""; }

static void emit(const std::string& event,
                 std::initializer_list<std::pair<const char*, std::string>> kv) {
    std::cout << "{\"event\":\"" << event << "\"";
    for (auto& p : kv) std::cout << ",\"" << p.first << "\":" << p.second;
    std::cout << "}\n";
    std::cout.flush();
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

static double vec_norm(const Vector& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

int main(int argc, char** argv) {
    Args a;
    if (!parse_args(argc, argv, a)) return 2;

    // Load basis (columns = basis vectors)
    Matrix B;
    int n = 0;
    if (!load_basis(a.basis_path, B, n)) return 3;

    Matrix Binv;
    if (!invert_basis(B, Binv)) {
        std::cerr << "Basis is singular\n";
        return 4;
    }

    // Sampler parameter block (same structure as gibbs_cli.cpp)
    GibbsParams params;
    params.sigma       = a.sigma;
    params.r           = a.r;
    params.tail_B      = a.tail_B;
    params.tau         = a.tau;
    params.num_samples = a.batch;
    params.num_chains  = a.num_chains;
    params.thinning    = a.thinning;
    try {
        params.scan    = parse_scan(a.scan);
        params.gpu_rng = parse_gpu_rng(a.gpu_rng);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n"; return 5;
    }

    SamplerFn sampler_fn;
    try { sampler_fn = pick_sampler(a.sampler_name); }
    catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 6; }

    // Open log files
    std::ofstream log_csv;
    if (!a.log_csv.empty()) {
        log_csv.open(a.log_csv);
        log_csv << "t_wall_s,samples_total,samples_unique,best_norm,"
                   "rate_samples_per_s\n";
    }
    std::ofstream short_csv;
    if (!a.short_vectors_csv.empty()) {
        short_csv.open(a.short_vectors_csv);
        short_csv << "t_wall_s,samples_total,norm,vector\n";
    }

    // Uniqueness tracking (capped for memory safety)
    constexpr size_t MAX_SEEN = 8'000'000;
    std::unordered_set<std::vector<int32_t>, ZHasher> seen;
    seen.reserve(1 << 16);

    long long samples_total  = 0;
    long long samples_unique = 0;
    double best_norm = std::numeric_limits<double>::infinity();
    Vector best_vec(n, 0.0);

    auto t_start         = std::chrono::steady_clock::now();
    auto t_last_progress = t_start;
    long long samples_at_last_progress = 0;

    // Startup event
    emit("start", {
        {"n",          jn(n)},
        {"sampler",    jstr(a.sampler_name)},
        {"sigma",      jn(a.sigma)},
        {"bound",      jn(a.bound)},
        {"batch",      jn(a.batch)},
        {"num_chains", jn(a.num_chains)},
        {"scan",       jstr(a.scan)},
        {"thinning",   jn(a.thinning)},
        {"gpu_rng",    jstr(a.gpu_rng)},
        {"seed",       jn((long long)a.seed)},
    });

    // Fixed inputs for each call
    Vector c_vec(n, 0.0);
    Vector x0(n, 0.0);

    unsigned long long seed_counter = a.seed;
    bool done = false;

    while (!done) {
        // Fresh RNG per batch so chains don't collide across calls
        std::mt19937_64 rng(seed_counter);
        seed_counter += 0x9E3779B97F4A7C15ull;

        Samples batch_samples;
        params.tau         = a.tau;           // only first call will have it
        params.num_samples = a.batch;

        // Reset start for each batch — simplest and safe; the sampler
        // does its own burn-in via params.tau. We leave x0 = 0.
        Vector x0_local = x0;

        sampler_fn(B, c_vec, x0_local, params, rng, &batch_samples);

        // After first batch, turn off burn-in
        a.tau = 0;

        // samples layout matches gibbs_cli: each entry is one Vector
        // of length n. The sampler stores num_samples * num_chains
        // rows, interleaved per the baseline convention.
        // We don't care about the chain index for SVP — we iterate
        // over all rows and check ||x||.
        std::vector<int32_t> z(n);
        for (const auto& x : batch_samples) {
            if ((int)x.size() != n) continue;
            double nrm = vec_norm(x);
            if (nrm <= 0.0) continue;  // skip the origin

            // Fold to z-space for uniqueness. z = Binv * x.
            bool bad = false;
            for (int i = 0; i < n; ++i) {
                double zi = 0.0;
                for (int j = 0; j < n; ++j)
                    zi += Binv[i][j] * x[j];
                long long zr = (long long)std::llround(zi);
                if (zr > INT32_MAX || zr < INT32_MIN) { bad = true; break; }
                z[i] = (int32_t)zr;
            }

            ++samples_total;
            if (!bad && seen.size() < MAX_SEEN) {
                if (seen.insert(z).second) ++samples_unique;
            }

            if (nrm < best_norm) {
                best_norm = nrm;
                best_vec  = x;
                auto t_now = std::chrono::steady_clock::now();
                double t_wall = std::chrono::duration<double>(
                    t_now - t_start).count();

                // Emit new-best event
                std::ostringstream vec_json;
                vec_json << "[";
                for (int i = 0; i < n; ++i) {
                    if (i) vec_json << ",";
                    vec_json << x[i];
                }
                vec_json << "]";

                emit("new_best", {
                    {"t_wall_s",       jn(t_wall)},
                    {"samples_total",  jn(samples_total)},
                    {"samples_unique", jn(samples_unique)},
                    {"norm",           jn(best_norm)},
                    {"ratio_to_bound", jn(best_norm / a.bound)},
                    {"vector",         vec_json.str()},
                });

                if (short_csv) {
                    short_csv << t_wall << "," << samples_total << ","
                              << best_norm << ",\"";
                    for (int i = 0; i < n; ++i) {
                        if (i) short_csv << ' ';
                        short_csv << x[i];
                    }
                    short_csv << "\"\n";
                    short_csv.flush();
                }

                if (best_norm < a.bound) {
                    emit("bound_reached", {
                        {"t_wall_s",      jn(t_wall)},
                        {"samples_total", jn(samples_total)},
                        {"norm",          jn(best_norm)},
                        {"bound",         jn(a.bound)},
                    });
                    done = true;
                    break;
                }
            }
        }

        // Progress heartbeat
        auto t_now = std::chrono::steady_clock::now();
        double since_progress = std::chrono::duration<double>(
            t_now - t_last_progress).count();
        if (samples_total - samples_at_last_progress >= a.progress_every
            || since_progress >= 5.0) {
            double t_wall = std::chrono::duration<double>(
                t_now - t_start).count();
            double rate = since_progress > 0
                ? (double)(samples_total - samples_at_last_progress)
                    / since_progress
                : 0.0;
            if (log_csv) {
                log_csv << t_wall << "," << samples_total << ","
                        << samples_unique << "," << best_norm << ","
                        << rate << "\n";
                log_csv.flush();
            }
            emit("progress", {
                {"t_wall_s",           jn(t_wall)},
                {"samples_total",      jn(samples_total)},
                {"samples_unique",     jn(samples_unique)},
                {"best_norm",          jn(best_norm)},
                {"ratio_to_bound",     jn(best_norm / a.bound)},
                {"rate_samples_per_s", jn(rate)},
            });
            t_last_progress = t_now;
            samples_at_last_progress = samples_total;
        }

        // Budgets
        if (a.max_samples > 0 && samples_total >= a.max_samples) {
            emit("budget_exhausted", {
                {"reason",        jstr("max_samples")},
                {"samples_total", jn(samples_total)},
                {"best_norm",     jn(best_norm)},
            });
            break;
        }
        if (a.max_seconds > 0) {
            double t_wall = std::chrono::duration<double>(
                t_now - t_start).count();
            if (t_wall >= a.max_seconds) {
                emit("budget_exhausted", {
                    {"reason",        jstr("max_seconds")},
                    {"t_wall_s",      jn(t_wall)},
                    {"samples_total", jn(samples_total)},
                    {"best_norm",     jn(best_norm)},
                });
                break;
            }
        }
    }

    // Final summary
    auto t_now = std::chrono::steady_clock::now();
    double t_wall = std::chrono::duration<double>(t_now - t_start).count();
    std::ostringstream vec_json;
    vec_json << "[";
    for (int i = 0; i < n; ++i) {
        if (i) vec_json << ",";
        vec_json << best_vec[i];
    }
    vec_json << "]";
    emit("finish", {
        {"t_wall_s",       jn(t_wall)},
        {"samples_total",  jn(samples_total)},
        {"samples_unique", jn(samples_unique)},
        {"best_norm",      jn(best_norm)},
        {"bound",          jn(a.bound)},
        {"ratio_to_bound", jn(best_norm / a.bound)},
        {"best_vector",    vec_json.str()},
    });

    return 0;
}
