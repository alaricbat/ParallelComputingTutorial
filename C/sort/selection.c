#include <stdlib.h>
#include <stdio.h>
#include <omp.h>

#define NUM_THREADS 5

int ar[] = {100, 200, 10, 20, 300, 40, 2, 1, 3, 4};

void swap(int *a, int *b) {
    int t = *a;
    *a = *b;
    *b = t;
}

void execute() {

    int n = sizeof(ar) / sizeof(ar[0]);

    for (int i = 0; i < n - 1; ++i) {
        int global_min_idx = i;
        #pragma omp parallel default(none) shared(ar, n, global_min_idx) firstprivate(i) num_threads(NUM_THREADS)
        {
            int local_min_idx = global_min_idx;
            int j;
            #pragma omp for nowait
            for (j = i + 1; j < n; ++j) {
                if (ar[j] < ar[local_min_idx]) {
                    local_min_idx = j;
                }
            }

            #pragma omp critical
            {
                if (ar[local_min_idx] < ar[global_min_idx]) {
                    global_min_idx = local_min_idx;
                }
            }
        }
        if (i != global_min_idx) {
            swap(&ar[i], &ar[global_min_idx]);
        }
    }

    for (int i = 0; i < n; ++i) {
        printf(" %d ", ar[i]);
    }

}

int main() {

    execute();

    return 0;
}