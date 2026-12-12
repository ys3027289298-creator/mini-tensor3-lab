#include <stddef.h>
float t3_iou(const int *a, const int *b, size_t n);
void t3_iou_batch(const int *a, const int *b, const size_t *sizes,
                  size_t nb, float *out);
