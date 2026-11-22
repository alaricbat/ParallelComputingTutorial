#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <omp.h>
#include <stdbool.h>

#define COUNT 50000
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
            // 處理右半邊子陣列：範圍為 [j + 1 ... start + len - 1]
            //
            // 【為什麼是 (start + len) - (j + 1)，而不是 len - (j + 1)？】
            // 因為 j 是整個陣列的「絕對索引」，而 len 只是當前子陣列的「局部長度」。
            //
            // 舉例：假設陣列 a 共 10 個元素 (索引 0~9)，目前遞迴正在處理後半段：
            //   - start = 5 (從索引 5 開始)
            //   - len = 5   (涵蓋索引 5, 6, 7, 8, 9，共 5 個元素)
            //   - 假設分割結束後，j 停在索引 7 (5~7 歸左半邊，8~9 歸右半邊)：
            //
            //   1. 正確寫法 (start + len) - (j + 1)：
            //      - 當前子陣列結束邊界：5 + 5 = 10
            //      - 右半邊起點：7 + 1 = 8
            //      - right_len = 10 - 8 = 2 (正確算出索引 8, 9 共 2 個元素)
            //
            //   2. 錯誤寫法 len - (j + 1)：
            //      - right_len = 5 - (7 + 1) = -3 (直接拿局部長度減絕對索引，會算出負數)
            sort(a, j + 1, right_len);
        }
    }

}

void execute() {

    omp_set_max_active_levels(2);

    #pragma omp parallel default(none) shared(ar) num_threads(TH_NUM)
    {
        #pragma omp single
        {
            __attribute__((unused)) int len = sizeof(ar) / sizeof(ar[0]);
            sort(ar, 0, len);
        }

    }

}

int main() {
    init();

    toggle_time(0, "Time of execute() [Parallel]");
    execute();
    toggle_time(0, "Time of execute() [Parallel]");

    return(0);
}