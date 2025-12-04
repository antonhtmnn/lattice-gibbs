#include <cstdio>
#include <vector>
#include <cmath>
#include <omp.h>

int main() {
    const int n = 1 << 20;

    std::vector<float> a(n, 1.0f), b(n, 2.0f), c(n, 0.0f);
    float* ap = a.data();
    float* bp = b.data();
    float* cp = c.data();

    // Sichtbare Geräte (>=1 wenn GPU-Offload klappt)
    int ngpu = omp_get_num_devices();
    std::printf("OpenMP devices: %d\n", ngpu);

    int ran_on_host = 1;
    #pragma omp target map(from:ran_on_host)
    { ran_on_host = omp_is_initial_device(); }
    std::printf("ran_on_host=%d (0=GPU, 1=Host)\n", ran_on_host);

    #pragma omp target teams distribute parallel for \
            map(to: ap[0:n], bp[0:n]) map(from: cp[0:n])
    for (int i = 0; i < n; ++i) {
        cp[i] = ap[i] + bp[i];
    }

    double err = 0.0;
    for (int i = 0; i < n; ++i) err += std::abs(c[i] - 3.0f);
    std::printf("Sample: c[0]=%.1f, c[42]=%.1f, total_err=%.1f\n", c[0], c[42], err);
    return 0;
}
