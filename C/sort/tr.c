
#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <string.h>
#include <stdbool.h>

#define MAX_TIMER_SLOTS 64
#define TH_NUM 3

int ar[] = {100, 200, 10, 20, 30, 40, 2, 1, 3, 4};

double toggle_time(int slot_idx, const char *label) {

    static struct timespec start_times[MAX_TIMER_SLOTS];
    static int is_timer_active[MAX_TIMER_SLOTS] = {0};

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

    double seconds =
            (double)(end_time.tv_sec - start_times[slot_idx].tv_sec);

    double nanoseconds =
            (double)(end_time.tv_nsec - start_times[slot_idx].tv_nsec);

    double elapsed_time = seconds + nanoseconds * 1e-9;

    printf("[%s] Executed time: %.6f s.\n",
           label, elapsed_time);

    return elapsed_time;
}

void swap(int *a, int *b) {
    int t = *a;
    *a = *b;
    *b = t;
}

void execute() {

    int n = sizeof(ar) / sizeof(ar[0]);
    int i;

    bool is_swapped = true;

    #pragma omp parallel default(none) shared(ar, n, is_swapped) num_threads(TH_NUM)
    {
        while (is_swapped) {

            #pragma omp barrier
            #pragma omp single
            {
                is_swapped = false;
            }

            #pragma omp for reduction(||:is_swapped)
            for (i = 0; i < n - 1; i += 2) {
                printf("THREAD ID = %d \n", omp_get_thread_num());
                if (ar[i] < ar[i + 1]) {
                    swap(&ar[i], &ar[i + 1]);
                    is_swapped = true;
                }
            }

            #pragma omp for reduction(||:is_swapped)
            for (i = 1; i < n - 1; i += 2) {
                printf("THREAD ID = %d \n", omp_get_thread_num());
                if (ar[i] < ar[i + 1]) {
                    swap(&ar[i], &ar[i + 1]);
                    is_swapped = true;
                }
            }
        }
    }

    for (int j = 0; j < n; ++j) {
        printf(" %d ", ar[j]);
    }
    printf("\n");

}

int main() {

    toggle_time(0, "Time of execute()");
    execute();
    toggle_time(0, "Time of execute()");

    return 0;
}
