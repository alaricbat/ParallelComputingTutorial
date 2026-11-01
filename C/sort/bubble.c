#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#define MAX_TIMER_SLOTS 64
#define TH_SZ 4
#define SZ 1000000

int ar[] = {100, 200, 10, 20, 30, 40, 2, 1, 3, 4};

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


void execute() {

    int n = sizeof(ar) / sizeof(ar[0]);

    for (int phase = 0; phase < n; phase++) {
        if (phase % 2 == 0) {
#pragma omp parallel for default(none) shared(ar, n) num_threads(TH_SZ)
            for (int i = 0; i < n - 1; i+=2) {
                if (ar[i] > ar[i+1]) {
                    int t = ar[i];
                    ar[i] = ar[i+1];
                    ar[i+1] = t;
                }
            }
        } else {
#pragma omp parallel default(none) shared(ar, n) num_threads(TH_SZ)
            {
                for(int i = 1; i < n - 1; i+=2) {
                    if (ar[i] > ar[i+1]) {
                        int t = ar[i];
                        ar[i] = ar[i+1];
                        ar[i+1] = t;
                    }
                }
            }
        }
    }

    for (int i = 0; i < n; i++) {
        printf(" %d ", ar[i]);
    }
    printf("\n");

}

int main() {

    toggle_time(0, "Time of execute()");

    execute();

    toggle_time(0, "Time of execute()");

    return 0;
}