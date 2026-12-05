
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

// ==============================
// Configuration
// ==============================
#define N 100000
#define MAX_TIMER_SLOTS 64

// ==============================
// Timer
// ==============================
double toggle_time(int slot_idx, const char *label) {

    static _Thread_local struct timespec start_times[MAX_TIMER_SLOTS];
    static _Thread_local int is_timer_active[MAX_TIMER_SLOTS] = {0};

    if (slot_idx < 0 || slot_idx >= MAX_TIMER_SLOTS) {
        exit(EXIT_FAILURE);
    }

    // Start timer
    if (!is_timer_active[slot_idx]) {

        clock_gettime(CLOCK_MONOTONIC, &start_times[slot_idx]);

        is_timer_active[slot_idx] = 1;

        return 0.0;
    }

    // Stop timer
    struct timespec end_time;

    clock_gettime(CLOCK_MONOTONIC, &end_time);

    is_timer_active[slot_idx] = 0;

    double seconds =
            (double)(end_time.tv_sec - start_times[slot_idx].tv_sec);

    double nanoseconds =
            (double)(end_time.tv_nsec - start_times[slot_idx].tv_nsec);

    double elapsed_time = seconds + nanoseconds * 1e-9;

    printf("\n[%s] Executed time: %.6f s.\n",
           label, elapsed_time);

    return elapsed_time;
}

// ==============================
// OpenMP Functions
// ==============================

// 1D
void add_1d(float *a, float *b, float *c) {

    #pragma omp parallel for
    for (int i = 0; i < N; i++) {

        c[i] = a[i] + b[i];

    }
}

// 2D
void add_2d(float *a, float *b, float *c) {

    int d1 = N / 5;
    int d2 = 5;

    #pragma omp parallel for collapse(2)
    for (int block = 0; block < d1; block++) {

        for (int thread = 0; thread < d2; thread++) {

            int i = block * d2 + thread;

            c[i] = a[i] + b[i];

        }
    }
}

// 3D
void add_3d(float *a, float *b, float *c) {

    int block_x = 2;
    int block_y = 3;

    int threads_per_block = block_x * block_y;

    int grid_blocks =
            (N + threads_per_block - 1) / threads_per_block;

    #pragma omp parallel for collapse(3)
    for (int block = 0; block < grid_blocks; block++) {

        for (int y = 0; y < block_y; y++) {

            for (int x = 0; x < block_x; x++) {

                int i = block * threads_per_block
                        + y * block_x + x;

                if (i < N) {
                    c[i] = a[i] + b[i];
                }

            }
        }
    }
}

// ==============================
// Host Function
// ==============================
void execute(void) {

    float a[N];
    float b[N];

    float c_first[N];
    float c_second[N];
    float c_third[N];

    int i;

    // 1. Initialize input arrays
    srand(42);

    for (i = 0; i < N; i++) {

        a[i] = rand() % 100;
        b[i] = rand() % 100;

    }

    // 2. Execute OpenMP Functions
    add_1d(a, b, c_first);

    add_2d(a, b, c_second);

    add_3d(a, b, c_third);

    // 3. Verify Results
    int correct = 1;

    for (i = 0; i < N; i++) {

        if (c_first[i] != c_second[i] ||
            c_first[i] != c_third[i]) {

            correct = 0;
            break;

        }
    }

    // 4. Display Results
    printf("\n===== OpenMP Results =====\n");

    printf("Number of elements: %d\n", N);

    printf("Number of OpenMP Threads: %d\n",
           omp_get_max_threads());

    printf("Result verification: %s\n",
           correct ? "PASS" : "FAIL");

    printf("\n===== First 10 Elements =====\n");

    printf("\nvec a:\n");

    for (i = 0; i < 10; i++) {
        printf("\t%g", a[i]);
    }

    printf("\nvec b:\n");

    for (i = 0; i < 10; i++) {
        printf("\t%g", b[i]);
    }

    printf("\nvec c_first:\n");

    for (i = 0; i < 10; i++) {
        printf("\t%g", c_first[i]);
    }

    printf("\nvec c_second:\n");

    for (i = 0; i < 10; i++) {
        printf("\t%g", c_second[i]);
    }

    printf("\nvec c_third:\n");

    for (i = 0; i < 10; i++) {
        printf("\t%g", c_third[i]);
    }

    printf("\n");
}

// ==============================
// Main
// ==============================
int main(void) {

    omp_set_dynamic(0);

    toggle_time(0, "Time of execute()");

    execute();

    toggle_time(0, "Time of execute()");

    return 0;
}
