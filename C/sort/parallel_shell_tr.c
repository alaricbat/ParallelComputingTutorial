
#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <string.h>
#include <stdbool.h>

#define MAX_TIMER_SLOTS 64
#define TH_NUM 3

int ar[] = {70, 10, 90, 40, 20, 80, 30, 60};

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

    int original_n = sizeof(ar) / sizeof(ar[0]);

    int n = 1;

    while (n < original_n) {
        n *= 2;
    }

    for (int R = n; R >= 2; R /= 2) {
        int half_R = R / 2;
        for (int i = 0; i < n / 2; ++i) {
            int pi = i % half_R;
            int offset = (i / half_R) * R;

            int left = pi + offset;
            int right = offset + (R - pi - 1);

            if (right < original_n && ar[left] > ar[right]) {
                swap(&ar[left], &ar[right]);
            }
        }
    }

    while (true) {

        bool is_swapped = false;

        for (int i = 0; i < original_n - 1; i += 2) {
            if (ar[i] > ar[i + 1]) {
                swap(&ar[i], &ar[i + 1]);
                is_swapped = true;
            }
        }

        for (int i = 1; i < original_n - 1; i += 2) {
            if (ar[i] > ar[i + 1]) {
                swap(&ar[i], &ar[i + 1]);
                is_swapped = true;
            }
        }

        if (!is_swapped) { break;}

    }

    for (int j = 0; j < original_n; ++j) {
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
