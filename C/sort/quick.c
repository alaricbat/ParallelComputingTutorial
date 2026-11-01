#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#pragma clang diagnostic push
#pragma ide diagnostic ignored "ArrayIndexOutOfBounds"
#define MAX_TIMER_SLOTS 64
#define TH_SZ 10
#define MAX_NUM 10000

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

int getPivot(int a[], int low, int high) {

    int mid = low + (high - low) / 2;
    int t;
    if (a[low] > a[mid]) {
        t = a[low];
        a[low] = a[mid];
        a[mid] = t;
    }
    if (a[low] > a[high]) {
        t = a[low];
        a[low] = a[high];
        a[high] = t;
    }
    if (a[mid] > a[high]) {
        t = a[mid];
        a[mid] = a[high];
        a[high] = t;
    }

    t = a[mid];
    a[mid] = a[high];
    a[high] = t;

    return a[high];
}

void sortInternal(int a[], int low, int high) {

    if (low >= high) return;

    int pivot = getPivot(a, low, high);

    int i = low;
    int j = high - 1;

    while (i <= j) {
        while (i <= j && a[i] < pivot) i++;
        while (i <= j && a[j] > pivot) j--;
        if (i <= j) {
            int t = a[i];
            a[i] = a[j];
            a[j] = t;
            i++;
            j--;
        }
    }

    int t = a[i];
    a[i] = a[high];
    a[high] = t;

    #pragma omp task default(none) firstprivate(a, low, i)
    {
        printf("[OMP-TASK 001]: Thread ID {%d} is executed.\n", omp_get_thread_num());
        sortInternal(a, low, i - 1);
    }

    #pragma omp task default(none) firstprivate(a, high, i)
    {
        printf("[OMP-TASK 001]: Thread ID {%d} is executed.\n", omp_get_thread_num());
        sortInternal(a, i + 1, high);
    }

}

void execute() {

    int n = sizeof(ar) / sizeof(ar[0]);

    #pragma omp parallel num_threads(TH_SZ) default(none) shared(ar, n)
    {
        #pragma omp single nowait
        {
            printf("[OMP-SINGLE]: Thread ID {%d} is executed.\n", omp_get_thread_num());
            sortInternal(ar, 0, n);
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
#pragma clang diagnostic pop
