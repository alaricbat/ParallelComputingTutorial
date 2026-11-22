#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <omp.h>

#define COUNT 1000
#define MAX_TIMER_SLOTS 64
#define TOTAL_JOBS 10
#define TH_NUM 8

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

    printf("\n[%s] Executed time: %.6f s.\n", label, elapsed_time);

    return elapsed_time;
}

void init() {

    for (int i = 0; i < COUNT; ++i) {
        ar[i] = (int)arc4random_uniform(1000);
    }

}

int getPivot(int size) {
    return size / 2;
}

void swap(int *a, int *b) {
    int t = *a;
    *a = *b;
    *b = t;
}

void sort(int a[], int start, int len) {

    if (len <= 1) {
        return;
    }

    int pivot_val = a[start + getPivot(len)];

    int i = start - 1;
    int j = start + len;

    while (1) {
        do {
            i++;
        } while (a[i] < pivot_val);

        do {
            j--;
        } while (a[j] > pivot_val);

        if (i > j) break;

        swap(&a[i], &a[j]);
    }

    #pragma omp sections
    {
        #pragma omp section
        {
            int left_len = j - start + 1;
            sort(a, start, left_len);
        }
        #pragma omp section
        {
            int right_len = (start + len) - (j + 1);
            sort(a, j + 1, right_len);
        }
    }

}

void execute(bool is_parallel) {

    omp_set_max_active_levels(2);

    #pragma omp parallel default(none) shared(ar) num_threads(TH_NUM) if(is_parallel)
    {
        #pragma omp single
        {
            int len = sizeof(ar) / sizeof(ar[0]);
            sort(ar, 0, len);
        }

    }

    printf("The minimum number is: {%d}", ar[0]);

}

int main() {
    init();

    toggle_time(0, "Time of execute() [Parallel]");
    execute(true);
    toggle_time(0, "Time of execute() [Parallel]");

    toggle_time(0, "Time of execute() [Serial]");
    execute(false);
    toggle_time(0, "Time of execute() [Serial]");

    return(0);
}