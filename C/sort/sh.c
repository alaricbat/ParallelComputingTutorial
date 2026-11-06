
#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <string.h>

#define MAX_TIMER_SLOTS 64
#define STRING_SIZE 100
#define MAX_NUM 1000
#define SORT_ORDER 0

// --------------------------------------------------
// Timer
// --------------------------------------------------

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

// --------------------------------------------------
// Compare two indices
// -1 represents padding (positive infinity)
// --------------------------------------------------

int compare_index(char **key, int a, int b) {

    if (a == -1 && b == -1) {
        return 0;
    }

    if (a == -1) {
        return 1;
    }

    if (b == -1) {
        return -1;
    }

    return strcmp(key[a], key[b]);
}

// --------------------------------------------------
// Compare and Exchange
// --------------------------------------------------

void comp_exchange2(
        char **key,
        int *t,
        int a,
        int b,
        int ascending
) {

    int comparison = compare_index(key, t[a], t[b]);

    if (ascending) {

        if (comparison > 0) {

            int tmp = t[a];
            t[a] = t[b];
            t[b] = tmp;
        }

    } else {

        if (comparison < 0) {

            int tmp = t[a];
            t[a] = t[b];
            t[b] = tmp;
        }
    }
}

// --------------------------------------------------
// Calculate next power of two
// --------------------------------------------------

int next_power_of_two(int n) {

    int size = 1;

    while (size < n) {
        size *= 2;
    }

    return size;
}

// --------------------------------------------------
// Bitonic Sorting Network
// --------------------------------------------------

void shsort(int n, char **key, int *t, int para) {

    if (n <= 1) {
        return;
    }

    int size = next_power_of_two(n);

    // ----------------------------------------------
    // Initialize valid indices and padding
    // ----------------------------------------------

    for (int i = 0; i < size; i++) {

        if (i < n) {
            t[i] = i;
        } else {
            t[i] = -1;
        }
    }

    // ----------------------------------------------
    // Bitonic sorting network
    // ----------------------------------------------

    for (int k = 2; k <= size; k *= 2) {

        for (int j = k / 2; j > 0; j /= 2) {

#pragma omp parallel for if(para) schedule(static)

            for (int i = 0; i < size; i++) {

                int ixj = i ^ j;

                if (ixj > i) {

                    // Determine sorting direction

                    int ascending = ((i & k) == 0);

#if SORT_ORDER != 0
                    ascending = !ascending;
#endif

                    comp_exchange2(
                            key,
                            t,
                            i,
                            ixj,
                            ascending
                    );
                }
            }
        }
    }
}

// --------------------------------------------------
// Verify sorted result
// --------------------------------------------------

int verify_sorted(char **key, int *t, int n) {

    for (int i = 0; i < n; i++) {

        if (t[i] < 0) {
            return 0;
        }
    }

    for (int i = 0; i < n - 1; i++) {

        int comparison = strcmp(
                key[t[i]],
                key[t[i + 1]]
        );

#if SORT_ORDER == 0
        if (comparison > 0) {
            return 0;
        }
#else
        if (comparison < 0) {
            return 0;
        }
#endif
    }

    return 1;
}

// --------------------------------------------------
// Generate random string data
// --------------------------------------------------

char **generate_data(int n) {

    char **key = malloc(n * sizeof(char *));

    if (key == NULL) {
        return NULL;
    }

    for (int i = 0; i < n; i++) {

        key[i] = calloc(STRING_SIZE, sizeof(char));

        if (key[i] == NULL) {

            for (int j = 0; j < i; j++) {
                free(key[j]);
            }

            free(key);

            return NULL;
        }

        int rndnum = 100 + rand() % (MAX_NUM - 100);

        snprintf(key[i], STRING_SIZE, "%d", rndnum);
    }

    return key;
}

// --------------------------------------------------
// Release memory
// --------------------------------------------------

void free_data(char **key, int n) {

    if (key == NULL) {
        return;
    }

    for (int i = 0; i < n; i++) {
        free(key[i]);
    }

    free(key);
}

// --------------------------------------------------
// Run one experiment
// --------------------------------------------------

void run_test(int n) {

    printf("\n====================================\n");
    printf("Number of elements: %d\n", n);
    printf("====================================\n");

    char **key = generate_data(n);

    if (key == NULL) {

        printf("Memory allocation failed!\n");
        return;
    }

    int size = next_power_of_two(n);

    int *t = malloc(size * sizeof(int));

    if (t == NULL) {

        printf("Memory allocation failed!\n");

        free_data(key, n);

        return;
    }

    char label[100];

    // ----------------------------------------------
    // Parallel
    // ----------------------------------------------

    snprintf(
            label,
            sizeof(label),
            "Parallel: shsort(%d)",
            n
    );

    toggle_time(0, label);

    shsort(n, key, t, 1);

    toggle_time(0, label);

    printf("Parallel verification: %s\n",
           verify_sorted(key, t, n) ? "PASS" : "FAIL");

    // ----------------------------------------------
    // Serial
    // ----------------------------------------------

    snprintf(
            label,
            sizeof(label),
            "Serial: shsort(%d)",
            n
    );

    toggle_time(0, label);

    shsort(n, key, t, 0);

    toggle_time(0, label);

    printf("Serial verification: %s\n",
           verify_sorted(key, t, n) ? "PASS" : "FAIL");

    // ----------------------------------------------
    // Release memory
    // ----------------------------------------------

    free(t);

    free_data(key, n);
}

// --------------------------------------------------
// Main
// --------------------------------------------------

int main() {

    srand((unsigned int)time(NULL));

    omp_set_dynamic(0);

    printf("OpenMP Maximum Threads: %d\n",
           omp_get_max_threads());

    printf("Bitonic Sorting Network - SHSORT\n");

    // Test different data sizes

    run_test(100);

    run_test(1000);

    run_test(10000);

    return 0;
}
