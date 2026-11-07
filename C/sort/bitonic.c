
#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#define MAX_TIMER_SLOTS 64
#define STRING_SIZE 100
#define MAX_NUM 1000
#define SORT_ORDER 0

#define MAX_TIMER_SLOTS 64
#define TH_SZ 4
#define SZ 1000000

int ar[] = {5, 1, 6, 3, 2, 4, 8, 7};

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

void swap(int *a, int *b) {
    int t = *a;
    *a = *b;
    *b = t;
}

void merge(int a[], int start, int len, int direction) {

    if (len <= 1) return;

    int k = len / 2;

    for (int i = start; i < start + k; i++) {
        if (!direction) {
            if (a[i] > a[i + k]) {
                swap(&a[i], &a[i + k]);
            }
        } else {
            if (a[i] < a[i + k]) {
                swap(&a[i], &a[i + k]);
            }
        }
    }

    #pragma omp task default(none) shared(a, start) firstprivate(k, direction)
    {
        merge(a, start, k, direction);
    }

    #pragma omp task default(none) shared(a, start) firstprivate(k, direction)
    {
        merge(a, start + k, k, direction);
    }

    #pragma omp taskwait

}

void sort(int a[], int start, int len, int direction) {

    if (len <= 1) return;

    int k = len / 2;

    #pragma omp task default(none) shared(a, start) firstprivate(k)
    {
        sort(a, start, k, 0);
    }
    #pragma omp task default(none) shared(a, start) firstprivate(k)
    {
        sort(a, start + k, k, 1);
    }
    #pragma omp taskwait

    merge(a, start, len, direction);
}

void execute() {
    #pragma omp single
    {
        int n = sizeof (ar) / sizeof (ar[0]);
        sort(ar, 0, n, 0);
        for (int i = 0; i < n; i++) {
            printf(" %d ", ar[i]);
        }
        printf("\n");
    }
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
