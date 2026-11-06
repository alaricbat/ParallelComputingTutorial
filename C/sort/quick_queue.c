#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <stdbool.h>
#include <setjmp.h>

#pragma clang diagnostic push
#pragma ide diagnostic ignored "ArrayIndexOutOfBounds"

#define TH_NUM 8
#define MAX_TIMER_SLOTS 64
#define MAX_QUEUE_SIZE 200000

static _Thread_local jmp_buf __global_env;
static _Thread_local const char *__exception_msg = NULL;

#define THROW(msg) do { __exception_msg = (msg); longjmp(__global_env, 1); } while(0)

int ar[] = {100, 200, 10, 20, 30, 40, 2, 1, 3, 4};

typedef struct {
    int start;
    int len;
} Task;

typedef struct Queue {
    Task tasks[MAX_QUEUE_SIZE];
    int front;
    int rear;
    bool (*enqueue)(Task t);
    Task (*dequeue)();
    bool (*isFull)();
    bool (*isEmpty)();
} Queue;

static Queue queue_instance;
static Queue *queue = &queue_instance;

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

bool isEmpty() {
    return queue->front == queue->rear;
}

bool isFull() {
    return (queue->rear + 1) % MAX_QUEUE_SIZE == queue->front;
}

bool enqueue(Task t) {
    if (queue->isFull()) {
        printf("[enqueue]: Queue is full.\n");
        return false;
    }
    queue->tasks[queue->rear] = t;
    queue->rear = (queue->rear + 1) % MAX_QUEUE_SIZE;
    return true;
}

Task dequeue() {
    if (queue->isEmpty()) {
        THROW("[dequeue]: Queue is empty.");
    }
    Task t = queue->tasks[queue->front];
    queue->front = (queue->front + 1) % MAX_QUEUE_SIZE;
    return t;
}

void init(Queue *q) {
    q->front = 0;
    q->rear = 0;
    q->enqueue = enqueue;
    q->dequeue = dequeue;
    q->isFull = isFull;
    q->isEmpty = isEmpty;
}

void swap(int *a, int *b) {
    int t = *a;
    *a = *b;
    *b = t;
}

int getPivot(int len) {
    return len / 2;
}

void sort(int a[]) {
    if (queue->isEmpty()) return;

    Task task;
    #pragma omp critical (queue_lock)
    {
        task = queue->dequeue();
    }

    int pivot = task.start + getPivot(task.len);
    int pivot_val = a[pivot];
    int i = task.start;
    int j = task.start + task.len - 1;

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

    for (int t_idx = task.start; t_idx < task.start + task.len; t_idx++) {
        if (a[t_idx] == pivot_val) {
            pivot = t_idx;
            break;
        }
    }

    Task left_task;
    left_task.start = task.start;
    left_task.len = pivot - task.start;

    Task right_task;
    right_task.start = pivot + 1;
    right_task.len = (task.start + task.len) - (pivot + 1);

    #pragma omp critical (queue_lock)
    {
        if (left_task.len > 1) {
            queue->enqueue(left_task);
        }

        if (right_task.len > 1) {
            queue->enqueue(right_task);
        }
    }

}

void execute() {
    int n = sizeof(ar) / sizeof(ar[0]);

    Task task;
    task.start = 0;
    task.len = n;
    queue->enqueue(task);

    while (!queue->isEmpty()) {
        sort(ar);
    }

    for (int i = 0; i < n; i++) {
        printf(" %d ", ar[i]);
    }
    printf("\n");
}

int main() {
    toggle_time(0, "Time of execute()");
    init(queue);
    #pragma omp parallel default(none) num_threads(8)
    {
        #pragma omp single
        {
            execute();
        }
    }
    toggle_time(0, "Time of execute()");
    return 0;
}

#pragma clang diagnostic pop