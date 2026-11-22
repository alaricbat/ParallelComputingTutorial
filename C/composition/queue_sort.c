#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <omp.h>
#include <stdbool.h>
#include <setjmp.h>


#define COUNT 10
#define MAX_TIMER_SLOTS 64
#define TOTAL_JOBS 10
#define TH_NUM 8
#define MAX_QUEUE_SIZE 200000

static _Thread_local jmp_buf __global_env;
static _Thread_local const char *__exception_msg = NULL;
#define THROW(msg) do { __exception_msg = (msg); longjmp(__global_env, 1); } while(0)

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

typedef struct{
    int start;
    int len;
} Task;

typedef struct {
    int front;
    int rear;
    Task tasks[MAX_QUEUE_SIZE];
    void (*enqueue)(Task t);
    Task (*dequeue)();
    bool (*isEmpty)();
    bool (*isFull)();
} Queue;

static Queue queue_instance;

bool isEmpty() {
    return queue_instance.rear == queue_instance.front;
}

bool isFull() {
    if (queue_instance.rear == MAX_QUEUE_SIZE - 1) {
        return true;
    }
    return false;
}

void enqueue(Task t) {
    if (isFull()) {
        return;
    }
    queue_instance.tasks[queue_instance.rear] = t;
    queue_instance.rear++;
}

Task dequeue() {
    if (queue_instance.isEmpty()) {
        THROW("[dequeue]: Queue is empty.");
    }
    return queue_instance.tasks[queue_instance.front++];
}

void init_queue() {
    queue_instance.rear = 0;
    queue_instance.front = 0;
    queue_instance.enqueue = enqueue;
    queue_instance.dequeue = dequeue;
    queue_instance.isEmpty = isEmpty;
    queue_instance.isFull = isFull;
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

void sort(int a[], Task t) {

    if (t.len <= 1) {
        return;
    }

    int pivot_val = a[t.start + getPivot(t.len)];

    int i = t.start - 1;
    int j = t.start + t.len;

    while (1) {
        #pragma omp parallel sections num_threads(TH_NUM)
        {
            #pragma omp section
            {
                do {
                    i++;
                } while (a[i] < pivot_val);
            }
            #pragma omp section
            {
                do {
                    j--;
                } while (a[j] > pivot_val);
            }
        }

        if (i > j) break;

        swap(&a[i], &a[j]);
    }

    #pragma omp parallel sections num_threads(TH_NUM)
    {
        #pragma omp section
        {
            Task left_task;
            left_task.start = t.start;
            left_task.len = j - t.start + 1;
            #pragma omp critical(en)
            enqueue(left_task);
        }
        #pragma omp section
        {
            Task right_task;
            right_task.start = j + 1;
            right_task.len = (t.start + t.len) - (j + 1);
            #pragma omp critical(en)
            enqueue(right_task);
        }
    }
}

void execute() {

    Task t;
    t.start = 0;
    t.len = sizeof(ar) / sizeof(ar[0]);
    enqueue(t);

    omp_set_max_active_levels(2);
    #pragma omp parallel default(none) shared(ar, queue_instance) num_threads(TH_NUM)
    {
        #pragma omp single
        {
            while (!queue_instance.isEmpty()) {
                Task tmp = dequeue();
                sort(ar, tmp);
            }
        }
    }

    for (int i = 0; i < sizeof(ar) / sizeof(ar[0]); i++) {
        printf(" %d ", ar[i]);
    }
    printf("\n");

}

int main() {

    init();
    init_queue();

    toggle_time(0, "Time of execute()");
    execute();
    toggle_time(0, "Time of execute()");

    return(0);
}