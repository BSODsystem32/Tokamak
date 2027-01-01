// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
#pragma once

#include "tkm_gpu_internal.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#define BENCH_CHECK(test) do { if (!(test)) { \
    fprintf(stderr, "benchmark failed at %s:%d (%s)\n", __FILE__, __LINE__, #test); \
    exit(EXIT_FAILURE); \
} } while (0)

namespace bench {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline void fence() {
    BENCH_CHECK(cudaDeviceSynchronize() == cudaSuccess);
}

inline int number(const char *arg, int min_value, int max_value) {
    char *end = nullptr;
    long value = strtol(arg, &end, 10);
    BENCH_CHECK(end != arg && !*end && value >= min_value && value <= max_value);
    return static_cast<int>(value);
}

template<typename T>
inline void read_device(T *output, const T *input, size_t count) {
    BENCH_CHECK(output && input && count > 0 && count <= SIZE_MAX / sizeof(T));
    BENCH_CHECK(cudaMemcpy(output, input, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
}

inline std::vector<unsigned char> load_bytes(const char *path, size_t limit) {
    FILE *fp = fopen(path, "rb");
    BENCH_CHECK(fp && fseek(fp, 0, SEEK_END) == 0);
    long size = ftell(fp);
    BENCH_CHECK(size > 0 && static_cast<size_t>(size) <= limit);
    rewind(fp);
    std::vector<unsigned char> bytes(static_cast<size_t>(size));
    BENCH_CHECK(fread(bytes.data(), 1, bytes.size(), fp) == bytes.size() && !ferror(fp));
    BENCH_CHECK(fclose(fp) == 0);
    return bytes;
}

} // namespace bench
