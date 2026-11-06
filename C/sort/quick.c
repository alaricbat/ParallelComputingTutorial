#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#pragma clang diagnostic push
#pragma ide diagnostic ignored "ArrayIndexOutOfBounds"
#define MAX_TIMER_SLOTS 64
#define TH_SZ 10
#define MAX_NUM 10000

int ar[] = {100, 200, 10, 20, 300, 40, 2, 1, 3, 4};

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

int getPivot(int n) {
    int median_index = n / 2;
    return median_index;
}

void sort(int a[], int start, int len) {

    if (len <= 1) return;

    int pivot = start + getPivot(len);
    int pivot_val = a[pivot];

    int i = start;
    int j = start + len - 1;

    while (i < j) {
        while (a[i] < a[pivot]) {
            i++;
        }
        while (a[j] > a[pivot]) {
            j--;
        }
        if (i < j) {
            swap(&a[i], &a[j]);
            i++;
            j--;
        }
    }

    for (int t = start; t < start + len; t++) {
        if (a[t] == pivot_val) {
            pivot = t;
            break;
        }
    }

    int left_len = pivot - start;
    #pragma omp task default(none) shared(a) firstprivate(start, left_len)
    {
        printf("[TASK - 1][LEFT]: Thread ID: {%d} executed. \n", omp_get_thread_num());
        sort(a, start, left_len);
    }

    int right_len = (start + len) - (pivot + 1);
    #pragma omp task default(none) shared(a, pivot) firstprivate(start, right_len)
    {
        printf("[TASK - 2][RIGHT]: Thread ID: {%d} executed. \n", omp_get_thread_num());
        sort(a, pivot + 1, right_len);
    }

    #pragma omp taskwait

}

void execute() {

    int n = sizeof(ar) / sizeof(ar[0]);

    #pragma omp parallel default(none) shared(ar, n) num_threads(TH_SZ)
    {
        #pragma omp single
        {
            printf("[TASK - MAIN]: Thread ID: {%d} executed. \n", omp_get_thread_num());
            sort(ar, 0, n);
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
