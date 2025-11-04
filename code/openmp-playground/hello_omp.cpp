#include <omp.h>
#include <iostream>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <algorithm>
#include <cmath>

using u64 = unsigned long long;

template <class F>
double time_it(const char* label, F&& fun, double& seconds, int repeats = 1) {
    double res = 0.0;
    seconds = 0.0;
    for (int r = 0; r < repeats; ++r) {
        auto t0 = std::chrono::high_resolution_clock::now();
        res = fun();
        auto t1 = std::chrono::high_resolution_clock::now();
        seconds += std::chrono::duration<double>(t1 - t0).count();
    }
    seconds /= repeats;
    std::cout << std::left << std::setw(24) << label
              << " sum=" << std::setprecision(17) << res
              << "  time=" << std::fixed << std::setprecision(6) << seconds << " s\n";
    return res;
}

double harmonic_serial(u64 N) {
    double sum = 0.0;
    for (u64 i = 0; i < N; ++i) {
        sum += 1.0 / (1.0 + static_cast<double>(i));
    }
    return sum;
}

double harmonic_omp_cpu(u64 N) {
    double sum = 0.0;
    #pragma omp parallel for reduction(+:sum) schedule(static)
    for (long long i = 0; i < (long long)N; ++i) {
        sum += 1.0 / (1.0 + static_cast<double>(i));
    }
    return sum;
}

double harmonic_omp_gpu(u64 N) {
    if (omp_get_num_devices() < 1) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double sum = 0.0;
    // Offload loop to GPU. reduction ensures a hierarchical reduction on device.
    #pragma omp target teams distribute parallel for map(to:N) map(tofrom:sum) reduction(+:sum) schedule(static)
    for (long long i = 0; i < (long long)N; ++i) {
        sum += 1.0 / (1.0 + (double)i);
    }
    return sum;
}

int main(int argc, char** argv) {
    u64 N = 200'000'000ULL; // 2e8 default for quick runs; pass bigger N via argv[1]
    if (argc > 1) {
        N = std::strtoull(argv[1], nullptr, 10);
    }

    std::cout << "OpenMP max threads (CPU): " << omp_get_max_threads() << "\n";
    std::cout << "OpenMP devices (GPU):     " << omp_get_num_devices() << "\n";
    std::cout << "N = " << N << "\n\n";

    // Warm-up GPU to avoid JIT in timing (small N)
    if (omp_get_num_devices() > 0) {
        volatile double warm = 0.0;
        u64 W = std::min<u64>(N, 1'000'000ULL);
        #pragma omp target teams distribute parallel for map(to:W) map(tofrom:warm) reduction(+:warm)
        for (long long i = 0; i < (long long)W; ++i) warm += 1.0 / (1.0 + (double)i);
        (void)warm;
    }

    double t_serial=0, t_cpu=0, t_gpu=0;
    double s_serial = time_it("serial (1 thread)", [&]{return harmonic_serial(N);}, t_serial);
    double s_cpu    = time_it("OpenMP CPU",        [&]{return harmonic_omp_cpu(N);}, t_cpu);
    double s_gpu    = time_it("OpenMP GPU offload", [&]{return harmonic_omp_gpu(N);}, t_gpu);

    // Check correctness (allow small FP differences)
    auto rel = [](double a, double b){
        return std::abs(a-b) / std::max(1.0, std::abs(a));
    };
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "\nrel. diff CPU vs serial: " << rel(s_serial, s_cpu) << "\n";
    if (!std::isnan(s_gpu)) {
        std::cout << "rel. diff GPU vs serial: " << rel(s_serial, s_gpu) << "\n";
    } else {
        std::cout << "GPU path skipped (no device or offload disabled)\n";
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\nSpeedups (vs serial):\n";
    std::cout << "  CPU: " << (t_serial / t_cpu) << "×\n";
    if (t_gpu > 0.0 && !std::isnan(s_gpu)) {
        std::cout << "  GPU: " << (t_serial / t_gpu) << "×\n";
        std::cout << "  GPU vs CPU: " << (t_cpu / t_gpu) << "×\n";
    }
    return 0;
}
