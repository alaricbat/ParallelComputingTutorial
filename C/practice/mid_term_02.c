#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#define MAX_TIMER_SLOTS 64
#define TH_SZ 8
#define POINTS 1000000
#define R 4.5

int ar[] = {38, 41, 42, 8};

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



void execute() {
    int num_threads, sample_points_per_thread;
    int i, th;
    int sum;
    sample_points_per_thread = POINTS / TH_SZ;
    sum = 0;

    static unsigned int seed = 123;

    #pragma omp parallel default(none) private(th, seed, i) shared(sample_points_per_thread, sum) num_threads(TH_SZ)
    {
        th = omp_get_thread_num();
        printf("[Thread][%d]: is running.\n", th);
        seed = 123 + th;
        double rand_no_x;
        double rand_no_y;
        #pragma omp parallel for default(none) private(seed, rand_no_x, rand_no_y) num_threads(TH_SZ) reduction(+:sum)
        for (i = 0; i < POINTS; i++) {
            rand_no_x = (double)(rand_r(&seed)) / (double)RAND_MAX * 10.0;
            rand_no_y = (double)(rand_r(&seed)) / (double)RAND_MAX * 10.0;
            if (((rand_no_x - 5) * (rand_no_x - 5) +
                 (rand_no_y - 5) * (rand_no_y - 5)) < (R * R))
                sum++;
        }
        printf("[Thread][%d]: is finished.\n", th);
    }

    int total_sampled_points = POINTS * num_threads;

    printf("Final area is: {%f} \n.", (double)sum / total_sampled_points) * (100.0 / (R * R));
}


int main() {

    toggle_time(0, "Time of execute()");
    execute();
    toggle_time(0, "Time of execute()");

    return 0;
}