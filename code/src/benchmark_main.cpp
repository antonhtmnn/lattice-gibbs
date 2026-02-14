#include <vector>
#include <random>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <string>
#include <stdexcept>

#include "../include/gibbs_samplers.hpp"

using Matrix = std::vector<std::vector<double>>;
using Vector = std::vector<double>;
using Samples = std::vector<Vector>;

static void usage(const char* prog) {
    std::cerr
        << "Usage: " << prog
        << " sampler m n sigma r tail_B tau num_samples num_chains scan [gpu_rng] thinning seed [data.txt] [samples.txt]\n"
        << "  sampler      : baseline | omp_cpu | omp_gpu\n"
        << "  m, n         : lattice dimension (rows, cols of B)\n"
        << "  sigma        : smoothing parameter\n"
        << "  r            : refinement parameter\n"
        << "  tail_B       : truncation parameter B (must be even)\n"
        << "  tau          : burn-in steps per chain\n"
        << "  num_samples  : number of recorded samples per chain\n"
        << "  num_chains   : number of independent chains\n"
        << "  scan         : uniform | cyclic | randperm\n"
        << "  gpu_rng      : philox | xoshiro | pcg   (optional; only used by omp_gpu)\n"
        << "  thinning     : keep every thinning-th sample after burn-in\n"
        << "  seed         : RNG seed (unsigned long long)\n"
        << "  data.txt     : optional; if given, read B,c,x0 from file\n"
        << "                 layout: B(m*n) row-major, then c(m), then x0(m)\n"
        << "  samples.txt  : optional; if given, store recorded samples in this file\n";
}

static void read_data_from_file(
    const std::string& filename,
    int m,
    int n,
    Matrix& B,
    Vector& c,
    Vector& x0
) {
    std::ifstream fin(filename);
    if (!fin) {
        throw std::runtime_error("Could not open data file: " + filename);
    }

    B.assign(m, Vector(n, 0.0));
    c.assign(m, 0.0);
    x0.assign(m, 0.0);

    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            if (!(fin >> B[row][col])) {
                throw std::runtime_error("Error reading B from data file");
            }
        }
    }
    for (int i = 0; i < m; ++i) {
        if (!(fin >> c[i])) {
            throw std::runtime_error("Error reading c from data file");
        }
    }
    for (int i = 0; i < m; ++i) {
        if (!(fin >> x0[i])) {
            throw std::runtime_error("Error reading x0 from data file");
        }
    }
}

static bool is_int_str(const char* s) {
    if (!s || !*s) return false;
    if (*s == '-' || *s == '+') ++s;
    if (!*s) return false;
    for (; *s; ++s) if (*s < '0' || *s > '9') return false;
    return true;
}

static ScanStrategy parse_scan(const std::string& s) {
    if (s == "uniform") return ScanStrategy::UniformRandom;
    if (s == "cyclic")  return ScanStrategy::Cyclic;
    if (s == "randperm")return ScanStrategy::RandomPermutation;
    throw std::runtime_error("Unknown scan strategy: " + s);
}

static GpuRng parse_gpu_rng(const std::string& s) {
    if (s == "philox")  return GpuRng::Philox;
    if (s == "xoshiro") return GpuRng::Xoshiro256pp;
    if (s == "pcg")     return GpuRng::PCG32;
    throw std::runtime_error("Unknown gpu_rng: " + s);
}

static const char* scan_to_string(ScanStrategy sc) {
    switch (sc) {
        case ScanStrategy::UniformRandom:     return "uniform";
        case ScanStrategy::Cyclic:            return "cyclic";
        case ScanStrategy::RandomPermutation: return "randperm";
        default:                              return "uniform";
    }
}

int main(int argc, char** argv) {
    if (argc < 1 + 12) {
        usage(argv[0]);
        return 1;
    }

    try {
        int argi = 1;
        std::string sampler_name = argv[argi++];

        int m = std::stoi(argv[argi++]);
        int n = std::stoi(argv[argi++]);
        double sigma = std::stod(argv[argi++]);
        int r = std::stoi(argv[argi++]);
        int tail_B = std::stoi(argv[argi++]);
        int tau = std::stoi(argv[argi++]);
        int num_samples = std::stoi(argv[argi++]);
        int num_chains  = std::stoi(argv[argi++]);

        std::string scan_str = argv[argi++];
        ScanStrategy scan = parse_scan(scan_str);

        // Optional: gpu_rng (only if next token is NOT an integer)
        GpuRng gpu_rng = GpuRng::Philox;
        if (argi < argc && !is_int_str(argv[argi])) {
            std::string rng_str = argv[argi++];
            gpu_rng = parse_gpu_rng(rng_str);
        }

        int thinning = std::stoi(argv[argi++]);
        unsigned long long seed = std::stoull(argv[argi++]);

        std::string data_file;
        std::string samples_file;
        bool use_file = false;
        bool write_samples = false;

        if (argi < argc) {
            data_file = argv[argi++];
            use_file = true;
        }
        if (argi < argc) {
            samples_file = argv[argi++];
            write_samples = true;
        }

        // Read data (or use defaults)
        Matrix B;
        Vector c, x0;

        if (use_file) {
            read_data_from_file(data_file, m, n, B, c, x0);
        } else {
            B.assign(m, Vector(n, 0.0));
            for (int i = 0; i < m && i < n; ++i) {
                B[i][i] = 1.0;
            }
            c.assign(m, 0.0);
            x0.assign(m, 0.0);
        }

        GibbsParams params;
        params.sigma = sigma;
        params.r = r;
        params.tail_B = tail_B;
        params.tau = tau;
        params.num_samples = num_samples;
        params.num_chains  = num_chains;
        params.scan = scan;
        params.gpu_rng = gpu_rng;
        params.thinning = thinning;

        std::mt19937_64 rng(seed);

        // Choose sampler function
        void (*sampler_fn)(
            const Matrix&,
            const Vector&,
            Vector&,
            const GibbsParams&,
            std::mt19937_64&,
            Samples*
        ) = nullptr;

        if (sampler_name == "baseline") {
            sampler_fn = &run_gibbs_baseline;
        } else if (sampler_name == "omp_cpu") {
            sampler_fn = &run_gibbs_omp_cpu;
        } else if (sampler_name == "omp_gpu") {
            sampler_fn = &run_gibbs_omp_gpu;
        } else {
            throw std::runtime_error("Unknown sampler: " + sampler_name);
        }

        Samples samples;
        Samples* samples_ptr = nullptr;
        if (write_samples) {
            samples_ptr = &samples;
        }

        // Benchmark
        using clock = std::chrono::steady_clock;
        auto t0 = clock::now();
        sampler_fn(B, c, x0, params, rng, samples_ptr);
        auto t1 = clock::now();

        // Calculate benchmark metrics
        double runtime_sec = std::chrono::duration<double>(t1 - t0).count();
        long long updates_per_chain =
            static_cast<long long>(tau) +
            static_cast<long long>(num_samples - 1) * static_cast<long long>(thinning);
        double total_updates =
            static_cast<double>(num_chains) * static_cast<double>(updates_per_chain);
        double updates_per_sec = (runtime_sec > 0.0) ? (total_updates / runtime_sec) : 0.0;

        // Write samples if requested
        if (write_samples) {
            std::ofstream fout(samples_file);
            if (!fout) {
                throw std::runtime_error("Could not open samples file for writing: " + samples_file);
            }
            // Each row = one state of length m.
            for (const auto& s : samples) {
                for (int i = 0; i < m; ++i) {
                    fout << s[i];
                    if (i + 1 < m) fout << ' ';
                }
                fout << '\n';
            }
        }

        // JSON output
        std::cout.setf(std::ios::fixed);
        std::cout << std::setprecision(6);
        std::cout
            << "{"
            << "\"sampler\":\"" << sampler_name << "\","
            << "\"m\":" << m << ","
            << "\"n\":" << n << ","
            << "\"sigma\":" << sigma << ","
            << "\"r\":" << r << ","
            << "\"tail_B\":" << tail_B << ","
            << "\"tau\":" << tau << ","
            << "\"num_samples\":" << num_samples << ","
            << "\"num_chains\":" << num_chains << ","
            << "\"scan\":\"" << scan_to_string(params.scan) << "\","
            << "\"thinning\":" << thinning << ","
            << "\"seed\":" << seed << ","
            << "\"runtime_sec\":" << runtime_sec << ","
            << "\"updates_per_sec\":" << updates_per_sec
            << "}\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error in benchmark_main: " << e.what() << "\n";
        return 2;
    }
}
