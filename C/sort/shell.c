#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#define COUNT 100000
#define MAX_TIMER_SLOTS 64
#define TH_SZ 10
#define MAX_NUM 10000

int ar[COUNT];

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

void init() {

    for (int i = 0; i < COUNT; ++i) {
        ar[i] = (int)arc4random_uniform(1000);
    }

}

void swap(int *a, int *b) {
    int t = *a;
    *a = *b;
    *b = t;
}

void execute() {

    int n = sizeof(ar) / sizeof(ar[0]);
    int i, j;

    #pragma omp parallel default(none) shared(n, j, ar)
    {
        int gap = n / 2;

        while (gap > 0) {
            #pragma omp for schedule(static) firstprivate(j)
            for (i = 0; i < n / 2; ++i) {
                for (j = i; (j + gap) < n; j+=gap) {
                    if (ar[j] > ar[j + gap]) {
                        swap(&ar[j], &ar[j + gap]);
                    }
                }
            }
            gap /= 2;
        }
    }

    for (i = 0; i < n; ++i) {
        printf(" %d ", ar[i]);
    }
    printf("\n");

}

int main() {

    toggle_time(0, "Time of execute()");

    init();

    omp_set_dynamic(0);
    omp_set_num_threads(TH_SZ);
    execute();

    toggle_time(0, "Time of execute()");

    return 0;
}