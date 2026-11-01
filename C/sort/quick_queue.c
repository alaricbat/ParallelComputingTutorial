#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#pragma clang diagnostic push
#pragma ide diagnostic ignored "ArrayIndexOutOfBounds"
#define MAX_TIMER_SLOTS 64
#define TH_SZ 10
#define MAX_NUM 10000
#define MAX_QUEUE_SIZE 200000

int ar[] = {100, 200, 10, 20, 30, 40, 2, 1, 3, 4};

typedef struct {
    int low;
    int high;
} Range;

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
        t = a[low]; a[low] = a[mid]; a[mid] = t;
    }
    if (a[low] > a[high]) {
        t = a[low]; a[low] = a[high]; a[high] = t;
    }
    if (a[mid] > a[high]) {
        t = a[mid]; a[mid] = a[high]; a[high] = t;
    }

    t = a[mid];
    a[mid] = a[high];
    a[high] = t;

    return a[high];
}

void queue_quick_sort(int a[], int total_size) {
    Range queue[MAX_QUEUE_SIZE];
    int head = 0;
    int tail = 0;

    int active_tasks = 0;

    queue[tail].low = 0;
    queue[tail].high = total_size - 1;
    tail = (tail + 1) % MAX_QUEUE_SIZE;
    active_tasks++;

    #pragma omp parallel num_threads(TH_SZ) default(none) shared(a, queue, head, tail, active_tasks)
    {
        while (active_tasks > 0) {
            Range task;
            int has_task = 0;

            #pragma omp critical(queue_lock)
            {
                if (head != tail) { // Queue 內還有任務
                    task = queue[head];
                    head = (head + 1) % MAX_QUEUE_SIZE;
                    has_task = 1;
                }
            }

            if (has_task) {
                int low = task.low;
                int high = task.high;

                if (low < high) {
                    int pivot = getPivot(a, low, high);

                    int i = low;
                    int j = high - 1;

                    while (i <= j) {
                        while (i <= j && a[i] < pivot) i++;
                        while (i <= j && a[j] > pivot) j--;
                        if (i <= j) {
                            int t = a[i]; a[i] = a[j]; a[j] = t;
                            i++; j--;
                        }
                    }

                    int t = a[i]; a[i] = a[high]; a[high] = t;

                    #pragma omp critical(queue_lock)
                    {
                        if (low < i - 1) {
                            printf("[OMP-QUEUE]: Thread ID {%d} pushed left range [%d, %d]\n", omp_get_thread_num(), low, i - 1);
                            queue[tail].low = low;
                            queue[tail].high = i - 1;
                            tail = (tail + 1) % MAX_QUEUE_SIZE;
                            active_tasks++;
                        }
                        if (i + 1 < high) {
                            printf("[OMP-QUEUE]: Thread ID {%d} pushed right range [%d, %d]\n", omp_get_thread_num(), i + 1, high);
                            queue[tail].low = i + 1;
                            queue[tail].high = high;
                            tail = (tail + 1) % MAX_QUEUE_SIZE;
                            active_tasks++;
                        }
                    }
                }

                #pragma omp atomic
                active_tasks--;
            }
            else {
                #pragma omp flush(active_tasks)
            }
        }
    }

}

void execute() {

    int n = sizeof(ar) / sizeof(ar[0]);

    queue_quick_sort(ar, n);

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
