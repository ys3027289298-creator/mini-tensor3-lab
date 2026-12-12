#include "focal.h"
#include <math.h>

/*
 * 二分类焦点损失（Lin et al., 2017）。
 *
 * 先把输入概率换成“真实类别”的预测概率 p_t：
 *   label=1（正样本）时 p_t = prob[i]；
 *   label=0（负样本）时 p_t = 1 - prob[i]。
 * 逐样本损失为
 *   FL_i = -(1 - p_t)^gamma * log(p_t)
 * 最后对 n 个样本取算术平均。
 *
 * 调制项必须是“一的补” (1 - p_t)^gamma；旧实现写成了 p_t^gamma，
 * 置信样本上把损失放大了若干个数量级。gamma == 0 时调制项恒为 1，
 * 公式退化为普通二元交叉熵 -mean(log p_t)。
 *
 * 累加用 double：两万项 float 顺序求和会累积可见的舍入误差，
 * 而返回值仍是 float，与头文件签名和调用方约定一致。
 */
float t3_focal(const float *prob, const int *label, size_t n, float gamma) {
    if (prob == 0 || label == 0 || n == 0) {
        return 0.0f;
    }

    double sum = 0.0;

    if (gamma == 0.0f) {
        /* 调制系数为 0：调制权重恒为 1，就是普通交叉熵。 */
        for (size_t i = 0; i < n; i++) {
            float p = label[i] ? prob[i] : 1.0f - prob[i];
            sum -= (double)logf(p);
        }
    } else if (gamma == 2.0f) {
        /* 最常用的 gamma=2：(1-p_t)^2 用一次乘法完成，省掉 powf。 */
        for (size_t i = 0; i < n; i++) {
            float p = label[i] ? prob[i] : 1.0f - prob[i];
            float weight = 1.0f - p;
            sum -= (double)(weight * weight) * (double)logf(p);
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            float p = label[i] ? prob[i] : 1.0f - prob[i];
            sum -= (double)powf(1.0f - p, gamma) * (double)logf(p);
        }
    }

    return (float)(sum / (double)n);
}
