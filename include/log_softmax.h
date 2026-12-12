#include <stddef.h>

/*
 * 数值稳定的 log-softmax：
 *   out[i] = x[i] - max(x) - log(sum_j exp(x[j] - max(x)))
 * 先减最大值再取指数，x 大到 100（甚至 1000）也不会 exp 溢出成 inf。
 * 输出全部 <= 0，且 exp(out) 之和为 1。
 *
 * 约定 n 为本次归一化的元素个数（一行）。n == 0 时直接返回。
 */
void t3_log_softmax(const float *x, float *out, size_t n);

/*
 * 批量行入口：rows 行、每行固定 3 个对数，行内做 log-softmax。
 * 与 t3_log_softmax 逐行调用语义相同（热路径用 1e-6 量级的高精度
 * 快速 exp/log）；实现按行分片到多个逻辑核并行，支撑千万/两千万行
 * 规模的耗时门禁（单线程 libm 标量在该规模下无法满足 37ms）。
 */
void t3_log_softmax_rows(const float *x, float *out, size_t rows);
