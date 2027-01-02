// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
#pragma once

#include "bench_utils.cuh"
#include <algorithm>
#include <iostream>

#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace bench {

inline int bind_caller(int cpu) {
    if (cpu < 0) return -1;
#ifdef _WIN32
    BENCH_CHECK(cpu < 8 * (int)sizeof(DWORD_PTR));
    DWORD_PTR mask = DWORD_PTR(1) << cpu;
    BENCH_CHECK(SetThreadAffinityMask(GetCurrentThread(), mask));
    GROUP_AFFINITY actual{};
    BENCH_CHECK(GetThreadGroupAffinity(GetCurrentThread(), &actual));
    BENCH_CHECK(actual.Group == 0 && actual.Mask == mask);
#elif defined(__linux__)
    BENCH_CHECK(cpu < CPU_SETSIZE);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    BENCH_CHECK(sched_setaffinity(0, sizeof(set), &set) == 0);
    BENCH_CHECK(sched_getaffinity(0, sizeof(set), &set) == 0);
    BENCH_CHECK(CPU_COUNT(&set) == 1 && CPU_ISSET(cpu, &set));
#else
    BENCH_CHECK(false);
#endif
    return cpu;
}

inline bool next_tick() {
    std::string cmd;
    BENCH_CHECK(std::getline(std::cin, cmd) && (cmd == "go" || cmd == "end"));
    return cmd == "go";
}

// Each group is one interval. Repeated calls and nested graph launches
// contribute to the denominator, never to the number of independent pairs.
template<class Fn>
void intervals(cudaStream_t stream, Fn call, int warm, int reps, int calls, bool wall = false) {
    BENCH_CHECK(warm >= 0 && reps >= 1 && reps <= 10000 && (calls == 1 || calls == 4));
    for (int i = 0; i < warm; ++i) call();
    fence();
    cudaEvent_t begin{}, end{};
    if (!wall) {
        BENCH_CHECK(cudaEventCreate(&begin) == cudaSuccess);
        BENCH_CHECK(cudaEventCreate(&end) == cudaSuccess);
    }
    const int groups = wall ? 5 : 9;
    double us[9];
    for (int i = 0; i < groups; ++i) {
        auto started = Clock::now();
        if (!wall) BENCH_CHECK(cudaEventRecord(begin, stream) == cudaSuccess);
        for (int j = 0; j < reps; ++j) call();
        if (wall) {
            fence();
            us[i] = 1000.0 * elapsed_ms(started);
        } else {
            float ms = 0;
            BENCH_CHECK(cudaEventRecord(end, stream) == cudaSuccess);
            BENCH_CHECK(cudaEventSynchronize(end) == cudaSuccess);
            BENCH_CHECK(cudaEventElapsedTime(&ms, begin, end) == cudaSuccess);
            us[i] = 1000.0 * ms;
        }
        BENCH_CHECK(us[i] > 0 && std::isfinite(us[i]));
    }
    if (!wall) {
        BENCH_CHECK(cudaEventDestroy(begin) == cudaSuccess);
        BENCH_CHECK(cudaEventDestroy(end) == cudaSuccess);
    }
    fence();
    printf("@bench {\"kind\":\"tick\",\"clock\":\"%s\",\"warmup\":%d,"
           "\"iterations\":%d,\"calls\":%d,\"interval_us\":[",
           wall ? "wall" : "event", warm, reps, calls);
    for (int i = 0; i < groups; ++i) printf("%s%.17g", i ? "," : "", us[i]);
    printf("]}\n");
    BENCH_CHECK(!fflush(stdout));
}

template<class Fn>
void host_burst(Fn call) {
    // Report CPU enqueue separately. The completed time includes the final fence.
    double submit[19], complete[19];
    fence();
    for (int i = -6; i < 19; ++i) {
        auto started = Clock::now();
        call();
        double pushed = 1000.0 * elapsed_ms(started);
        fence();
        double total = 1000.0 * elapsed_ms(started);
        if (i >= 0) {
            BENCH_CHECK(pushed > 0 && pushed <= total && std::isfinite(total));
            submit[i] = pushed;
            complete[i] = total;
        }
    }
    printf("@bench {\"kind\":\"tick\",\"clock\":\"submit\",\"warmup\":6,"
           "\"iterations\":1,\"calls\":1,\"interval_us\":[");
    for (int i = 0; i < 19; ++i) printf("%s%.17g", i ? "," : "", submit[i]);
    printf("],\"completed_us\":[");
    for (int i = 0; i < 19; ++i) printf("%s%.17g", i ? "," : "", complete[i]);
    printf("]}\n");
    BENCH_CHECK(!fflush(stdout));
}

inline double norm2(const std::vector<float>& values) {
    double sum = 0;
    for (float value : values) sum += (double)value * value;
    BENCH_CHECK(std::isfinite(sum) && sum > 0);
    return sum;
}

} // namespace bench
