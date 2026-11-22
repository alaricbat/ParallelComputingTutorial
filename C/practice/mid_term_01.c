#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#define MAX_TIMER_SLOTS 64
#define TH_SZ 4
#define SZ 1000000

int ar[] = {38, 41, 42, 8};

double toggle_time(int slot_idx, const char *label) {
    static __thread struct timespec start_times[MAX_TIMER_SLOTS];
    static __thread int is_timer_active[MAX_TIMER_SLOTS] = {0};

    if (slot_idx < 0 || slot_idx >= MAX_TIMER_SLOTS) {
        exit(EXIT_FAILURE);
    }

    if (!is_timer_active[slot_idx]) {
        clock_gettime(CLOCK_MONOTONIC, &start_times[slot_idx]);
        is_timer_active[slot_idx] = 1;
        return 0.0;
    }

    struct timespec end_time;
    clock_gettime(CLOCK_MONOTONIC, &end_time);
    is_timer_active[slot_idx] = 0;

    double seconds = (double)(end_time.tv_sec - start_times[slot_idx].tv_sec);
    double nanoseconds = (double)(end_time.tv_nsec - start_times[slot_idx].tv_nsec);
    double elapsed_time = seconds + nanoseconds * 1e-9;

    printf("[%s] Executed time: %.6f s.\n", label, elapsed_time);

    return elapsed_time;
}

int fib(int n) {
    if(n < 3) return(n);
    else return fib(n-1) + fib(n-2);
}

void execute() {
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    printf("[Thread][%d]: is running.\n", omp_get_thread_num());
    int th = omp_get_thread_num();
    int result = fib(ar[th]);
    printf("[Thread][%d]: gets the answer %d.\n", th, result);
    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = ((double)end.tv_sec - (double)start.tv_sec) * 1.0 +
                     ((double)end.tv_nsec - (double)start.tv_nsec) / 1e9;
    printf("[Thread][%d]: uses %.6f seconds.\n", th, elapsed);
    printf("[Thread][%d]: has completed mission.\n", th);
}


int main() {

    toggle_time(0, "Time of execute()");
    #pragma omp parallel default(none) num_threads(TH_SZ)
    {
        execute();
    }
    toggle_time(0, "Time of execute()");

    return 0;
}