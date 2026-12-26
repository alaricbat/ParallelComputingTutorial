cmake_minimum_required(VERSION 3.27)
project(ParallelComputingTutorial C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED COMPONENTS C)

add_executable(ParallelComputingTutorial
        C/main.c
        C/clause/clause_reduction.c
        C/clause/clause_if.c
        C/clause/clause_firstprivate.c
        C/clause/clause_shared.c
        C/clause/clause_private.c
        C/clause/clause_random.c
        C/clause/clause_array.c
        C/parallel/parallel_sequential.c
        C/parallel/parallel_direct.c
        C/parallel/parallel_for.c
        C/schedule/schedule_static.c
        C/schedule/schedule_dynamic.c
        C/schedule/schedule_guided.c
        C/schedule/schedule_fibs.c
        C/schedule/schedule_designed.c
        C/nowait/nowait.c
        C/section/section.c
        C/merge/merge.c
        C/nested/nested.c
        C/single/single.c
        C/master/master.c
        C/critical/critical.c
        C/critical/producer_consumer.c
        C/ordered/ordered.c
        C/practice/practice.c
        C/sort/bubble.c
        C/sort/quick.c
        C/sort/quick_queue.c
        C/sort/tr.c
        C/sort/bitonic.c
        C/practice/mid_term_01.c
        C/practice/mid_term_02.c
        C/practice/mid_term_03.c
        C/composition/decomposition.c
        C/composition/recursive_qsort.c
        C/composition/queue_sort.c
        C/composition/consumer_producer_sort_parallel.c
        C/composition/consumer_producer_sort.c
        C/composition/tree_reduction.c
        C/sort/shell.c
        C/sort/shell_sync.c
        C/cuda/add_mp.c
        C/cuda/add_serial.c
        C/sort/selection.c
        C/sort/insert.c
        C/sort/parallel_shell_tr.c)

target_link_libraries(ParallelComputingTutorial
        PRIVATE OpenMP::OpenMP_C
)
