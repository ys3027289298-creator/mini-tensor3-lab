#include "huber.h"
#include <math.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define T3_HUBER_SSE2 1
#endif

float t3_huber(const float *a, const float *b, size_t n, float delta) {
    float s = 0.0f;

#if defined(T3_HUBER_SSE2)
    /*
     * Huber 平滑误差（求和），阈值 delta：
     *   d <= delta -> 0.5*d^2；d > delta -> delta*(d - 0.5*delta)。
     * 用恒等式写成无分支形式（d = |a-b| >= 0）：
     *   H(d) = 0.5*min(d,delta)^2 + delta*max(d-delta, 0)
     * 两支在 d == delta 处都等于 0.5*delta^2，衔接相等；
     * 再用 SSE2 一次处理 4 对，避免随机误差分布下的分支预测损失。
     * 尾部不足 4 对时走下面的原始两段标量公式，小 n 与边界用例逐值一致。
     */
    __m128 vdelta = _mm_set1_ps(delta);
    __m128 vhalf  = _mm_set1_ps(0.5f);
    __m128 vzero  = _mm_setzero_ps();
    __m128 vsign  = _mm_set1_ps(-0.0f); /* 符号位掩码 0x80000000 */
    __m128 vacc   = vzero;

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 x = _mm_loadu_ps(a + i);
        __m128 y = _mm_loadu_ps(b + i);
        /* ANDNOT(符号位掩码, x-y) = 0x7fffffff & (x-y)，清掉符号位即取绝对值 */
        __m128 d = _mm_andnot_ps(vsign, _mm_sub_ps(x, y));
        __m128 m = _mm_min_ps(d, vdelta);
        __m128 e = _mm_max_ps(_mm_sub_ps(d, vdelta), vzero);
        __m128 quad = _mm_mul_ps(_mm_mul_ps(vhalf, m), m); /* 0.5*min(d,delta)^2 */
        __m128 lin  = _mm_mul_ps(vdelta, e);             /* delta*max(d-delta,0) */
        vacc = _mm_add_ps(vacc, _mm_add_ps(quad, lin));
    }

    float lane[4];
    _mm_storeu_ps(lane, vacc);
    s = (lane[0] + lane[1]) + (lane[2] + lane[3]);

    for (; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d <= delta) s += 0.5f * d * d;
        else s += delta * (d - 0.5f * delta);
    }
#else
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d <= delta) s += 0.5f * d * d;
        else s += delta * (d - 0.5f * delta);
    }
#endif

    return s;
}
