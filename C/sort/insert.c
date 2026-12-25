#include "stdio.h"

int ar[] = {100, 200, 10, 20, 30, 40, 2, 1, 3, 4};

void execute() {

    int n = sizeof(ar) / sizeof(ar[0]);

    for (int i = 1; i < n; ++i) {
        int j = i - 1;
        int tmp = ar[i];
        while (j >= 0 && tmp < ar[j]) {
            ar[j + 1] = ar[j];
            j--;
        }
        ar[j + 1] = tmp;
    }

    for (int i = 0; i < n; ++i) {
        printf(" %d ", ar[i]);
    }

}

int main() {

    execute();

    return 0;
}