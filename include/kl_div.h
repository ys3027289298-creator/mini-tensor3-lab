#ifndef T3_KL_DIV_H
#define T3_KL_DIV_H

#include <stddef.h>

/*
 * t3_kl —— KL 散度 KL(p||q) = sum p_i * log(p_i / q_i)。
 *
 * p 为第一个（采样/实际）分布，q 为第二个（参考）分布。约定：
 *   - 空指针或 n == 0  -> 0；
 *   - n == 1           -> 0（单桶上任何分布都是同一个退化分布，
 *                          散度按恒等公理为 0，与桶内取值无关）；
 *   - p_i == 0 的项按 0 * log(0 / q) = 0 跳过（p、q 同为 0 亦同）；
 *   - p_i > 0 而 q_i == 0 -> +inf（散度发散）。
 *
 * 输入为归一化分布时即标准 KL，由 Gibbs 不等式恒 >= 0；
 * 输入为未归一化的采样计数（两侧总量不同）时结果可正可负，
 * 两个分布换位置后符号相反。
 *
 * n 达到内部门槛时 t3_kl 自动分发到 t3_kl_fast（AVX2 向量快速
 * log + 按核分片并行），声明的入口符号不变。
 */
float t3_kl(const float *p, const float *q, size_t n);

/*
 * t3_kl_fast —— 与 t3_kl 同一公式的大规模批量入口（double 累加返回）。
 * 一般无需直接调用：t3_kl 在大 n 时会分发到这里。可用环境变量
 * T3_KL_THREADS（1..16）限制并行分片数，便于绑核复测。
 */
double t3_kl_fast(const float *p, const float *q, size_t n);

#endif /* T3_KL_DIV_H */
