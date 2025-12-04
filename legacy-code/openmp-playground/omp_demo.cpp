#include <iostream>
#include <omp.h>
#include <vector>

int main() {
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nt  = omp_get_num_threads();
        #pragma omp critical
        std::cout << "Hello from thread " << tid << " of " << nt << "\n";
    }

    const size_t N = 5'000'000'000;
    double sum = 0.0;

    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < N; ++i) {
        sum += 1.0 / (1.0 + i);
    }

    std::cout << "Sum = " << sum << " (N=" << N << ")\n";
    return 0;
}
