#include <stdio.h>
#include <omp.h>

#define ARR_SIZE 1024
#define THREAD_NUM 8

int main()
{
    // 變數統一在開頭宣告
    int arr[ARR_SIZE];
    int i;
    int n;
    int min_val;

    // 初始化陣列，填入測試數值
    for (i = 0; i < ARR_SIZE; i++)
    {
        arr[i] = i * 2;
    }
    arr[512] = -999; // 手動設定最小值，方便驗證結果

    n = ARR_SIZE;
    min_val = arr[0];
    int sum = 0;

    /*
     * 樹歸約（tree reduction）尋找 int 陣列最小值
     * 不使用 OpenMP 內建 reduction，手動實作樹狀歸約
     * 使用 8 個 thread，每輪將陣列有效長度折半，兩兩比較保留較小值
     */
    while (n > 1)
    {
        #pragma omp parallel num_threads(THREAD_NUM) default(none) shared(arr, n) reduction(+:sum) private(i)
        {
            // 並行迴圈：每個 i 對應 arr[i] 與 arr[i + n/2] 兩兩比較
            #pragma omp for
            for (i = 0; i < n / 2; i++)
            {
                sum += (arr[i + n/2] + arr[i]);
            }
        }
        n = n / 2; // 歸約後有效長度減半
    }

    printf("Sum is = %d\n", sum);
    printf("Average is = %d\n", sum / ARR_SIZE);
    getchar();
    return 0;
}
