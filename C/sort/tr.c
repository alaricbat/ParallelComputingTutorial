
#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <string.h>

#define MAX_TIMER_SLOTS 64
#define SZ 50001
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
// Compare and Exchange
// --------------------------------------------------

int comp_exchange(char **key, int *t, int a, int b) {

    int comparison = strcmp(key[t[a]], key[t[b]]);

#if SORT_ORDER == 0
    if (comparison > 0)
#else
        if (comparison < 0)
#endif
    {
        int tmp = t[a];

        t[a] = t[b];

        t[b] = tmp;

        return 1;
    }

    return 0;
}

// --------------------------------------------------
// Odd-Even Transposition Sort
// --------------------------------------------------

void trsort(int n, char **key, int *t, int para) {

    if (n <= 1) {
        return;
    }

    for (int i = 1; i <= n; i++) {

        int changed = 0;

        // ------------------------------------------
        // Odd phase
        // Compare (1,2), (3,4), (5,6) ...
        // ------------------------------------------

        if (i % 2 == 1) {

#pragma omp parallel for if(para) reduction(+:changed) schedule(static)

            for (int j = 0; j < n / 2; j++) {

                int a = 2 * j + 1;
                int b = 2 * j + 2;

                if (b < n) {

                    changed += comp_exchange(key, t, a, b);

                }
            }
        }

            // ------------------------------------------
            // Even phase
            // Compare (0,1), (2,3), (4,5) ...
            // ------------------------------------------

        else {

#pragma omp parallel for if(para) reduction(+:changed) schedule(static)

            for (int j = 0; j < n / 2; j++) {

                int a = 2 * j;
                int b = 2 * j + 1;

                changed += comp_exchange(key, t, a, b);
            }
        }

        // ------------------------------------------
        // Early termination
        // ------------------------------------------

        if (changed == 0) {
            break;
        }
    }
}

// --------------------------------------------------
// Initialize index array
// --------------------------------------------------

void initialize_index(int *t, int n) {

    for (int i = 0; i < n; i++) {

        t[i] = i;

    }
}

// --------------------------------------------------
// Verify sorted result
// --------------------------------------------------

int verify_sorted(char **key, int *t, int n) {

    for (int i = 0; i < n - 1; i++) {

        int comparison = strcmp(key[t[i]], key[t[i + 1]]);

#if SORT_ORDER == 0
        if (comparison > 0)
#else
            if (comparison < 0)
#endif
        {
            return 0;
        }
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

    int *t = malloc(n * sizeof(int));

    if (key == NULL || t == NULL) {

        printf("Memory allocation failed!\n");

        free_data(key, key == NULL ? 0 : n);
        free(t);

        return;
    }

    // ------------------------------------------
    // Parallel
    // ------------------------------------------

    initialize_index(t, n);

    char label[100];

    snprintf(label, sizeof(label),
             "Parallel: trsort(%d)", n);

    toggle_time(0, label);

    trsort(n, key, t, 1);

    toggle_time(0, label);

    printf("Parallel verification: %s\n",
           verify_sorted(key, t, n) ? "PASS" : "FAIL");

    // ------------------------------------------
    // Serial
    // ------------------------------------------

    initialize_index(t, n);

    snprintf(label, sizeof(label),
             "Serial: trsort(%d)", n);

    toggle_time(0, label);

    trsort(n, key, t, 0);

    toggle_time(0, label);

    printf("Serial verification: %s\n",
           verify_sorted(key, t, n) ? "PASS" : "FAIL");

    // ------------------------------------------
    // Release memory
    // ------------------------------------------

    free_data(key, n);

    free(t);
}

// --------------------------------------------------
// Main
// --------------------------------------------------

int main() {

    srand((unsigned int)time(NULL));

    omp_set_dynamic(0);

    printf("OpenMP Maximum Threads: %d\n",
           omp_get_max_threads());

    printf("Odd-Even Transposition Sort\n");

    // Test different data sizes

    run_test(10);

    run_test(1000);

    run_test(10000);

    run_test(50000);

    return 0;
}
