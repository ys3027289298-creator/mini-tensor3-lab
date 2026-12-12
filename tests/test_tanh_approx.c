#include <math.h>
#include <stdio.h>
#include "tanh_approx.h"

int main(void) {
    float x[20] = {0, -0.0f, 1, 100, 50, -100, -50, INFINITY, -INFINITY, NAN,
                   1e30f, -1e30f, 0.5f, -0.5f, 1e-8f, -1e-8f, 9.0f, -9.0f,
                   0.625f, -0.625f};
    float o[20];
    t3_tanh(x, o, 20);

    for (int i = 0; i < 20; i++)
        printf("tanh(%g) = %g\n", x[i], o[i]);

    /* 大输入饱和，不溢出 */
    if (!(o[3] == 1.0f && o[4] == 1.0f && o[5] == -1.0f && o[6] == -1.0f)) {
        printf("tanh: FAIL 大输入溢出\n");
        return 1;
    }
    if (!(o[7] == 1.0f && o[8] == -1.0f && isnan(o[9]))) {
        printf("tanh: FAIL 无穷/NaN\n");
        return 1;
    }
    /* 零、奇对称 */
    if (!(o[0] == 0.0f && !signbit(o[0]) && o[1] == 0.0f && signbit(o[1]))) {
        printf("tanh: FAIL 零\n");
        return 1;
    }
    if (fabsf(o[2] - 0.7615942f) > 1e-5f || o[13] != -o[12]) {
        printf("tanh: FAIL 数值或奇对称\n");
        return 1;
    }
    /* 小输入不能变成 0 */
    if (!(o[14] > 0.9e-8f && o[15] < -0.9e-8f)) {
        printf("tanh: FAIL 小输入\n");
        return 1;
    }
    /* 只有一个数也算对（无向量尾部问题） */
    float one_in = 50.0f, one_out = 0.0f;
    t3_tanh(&one_in, &one_out, 1);
    if (one_out != 1.0f) {
        printf("tanh: FAIL 单元素\n");
        return 1;
    }
    return 0;
}
