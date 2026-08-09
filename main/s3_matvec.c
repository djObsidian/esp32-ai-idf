#include "s3_matvec.h"

#include <string.h>
#include <math.h>
#include "esp_heap_caps.h"

#define LLM_INT8_ACT 1
#include "llm.h"

#define MAX_STAGED 64
static S3Q staged[MAX_STAGED];
static int n_staged = 0;

S3Q *s3_lookup(const struct QT *t) {
  for (int i = 0; i < n_staged; i++)
    if (staged[i].src == (const void *)t) return &staged[i];
  return NULL;
}

S3Q *s3_stage(const struct QT *t) {
  if (t->n_groups != 1 || t->cols > S3_MAX_COLS || n_staged >= MAX_STAGED)
    return NULL;
  int chunks = (t->cols + 31) / 32;
  int stride = chunks * 16;
  uint8_t *w = heap_caps_aligned_alloc(16, (size_t)t->rows * stride,
                                       MALLOC_CAP_SPIRAM);
  float *sc = heap_caps_malloc((size_t)t->rows * sizeof(float),
                               MALLOC_CAP_SPIRAM);
  if (!w || !sc) {
    if (w) heap_caps_free(w);
    if (sc) heap_caps_free(sc);
    return NULL;
  }
  for (int r = 0; r < t->rows; r++) {
    uint8_t *dst = w + (size_t)r * stride;
    memset(dst, 0x88, stride);  /* pad nibbles decode to 0 (activation pad is 0 anyway) */
    memcpy(dst, t->codes + (size_t)r * t->row_bytes, t->row_bytes);
    sc[r] = half2float(t->scales[r]);
  }
  S3Q *q = &staged[n_staged++];
  q->src = (const void *)t;
  q->w4 = w; q->scale = sc;
  q->rows = t->rows; q->cols = t->cols;
  q->n_chunks = chunks; q->stride = stride;
  return q;
}

/* Activation staging buffers. Written once per matvec by the calling core,
 * then read by both cores; the caller sequences the handoff. */
static int8_t xq_lin[S3_MAX_CHUNKS * 32] __attribute__((aligned(16)));
static int8_t xq_deint[S3_MAX_CHUNKS * 32] __attribute__((aligned(16)));

const int8_t *s3_prep_act(const float *x, int cols, int n_chunks,
                          int *sum_xq, float *x_scale) {
  int n = n_chunks * 32;
  /* Same quantization as llm.h quantize_act. */
  float xmax = 1e-8f;
  for (int j = 0; j < cols; j++) {
    float a = fabsf(x[j]);
    if (a > xmax) xmax = a;
  }
  float inv = 127.f / xmax;
  int sum = 0;
  for (int j = 0; j < cols; j++) {
    int qv = (int)lrintf(x[j] * inv);
    qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
    xq_lin[j] = (int8_t)qv;
    sum += qv;
  }
  memset(xq_lin + cols, 0, n - cols);
  /* Deinterleave to match the nibble order: low nibble of byte b is column
   * 2b, high nibble is column 2b+1. Per 32-column chunk the kernel MACs the
   * 16 even columns then the 16 odd columns. */
  for (int c = 0; c < n_chunks; c++) {
    const int8_t *src = xq_lin + c * 32;
    int8_t *dst = xq_deint + c * 32;
    for (int i = 0; i < 16; i++) {
      dst[i] = src[2 * i];
      dst[16 + i] = src[2 * i + 1];
    }
  }
  *sum_xq = sum;
  *x_scale = xmax / 127.f;
  return xq_deint;
}

static const uint8_t nib_mask[16] __attribute__((aligned(16))) = {
  0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F,
  0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F,
};

/* One row: 40-bit ACCX accumulates sum(code * xq) over n_chunks*32 columns.
 * |acc| <= 15*127*512 < 2^20, so the low 32 bits are the exact result.
 * Advances *pw by stride to the next row. */
static inline int32_t dot_i4_row(const uint8_t **pw, const int8_t *xd, int n_chunks) {
  const uint8_t *w = *pw;
  const int8_t *x = xd;
  const uint8_t *m = nib_mask;
  int32_t acc;
  int cnt = n_chunks;
  __asm__ __volatile__(
      "ee.zero.accx\n"
      "ssai 4\n"
      "ee.vld.128.ip q7, %[m], 0\n"
      "1:\n"
      "ee.vld.128.ip q0, %[w], 16\n"
      "ee.vld.128.ip q3, %[x], 16\n"
      "ee.vld.128.ip q4, %[x], 16\n"
      "ee.andq q1, q0, q7\n"
      "ee.vsr.32 q2, q0\n"
      "ee.andq q2, q2, q7\n"
      "ee.vmulas.s8.accx q1, q3\n"
      "ee.vmulas.s8.accx q2, q4\n"
      "addi %[cnt], %[cnt], -1\n"
      "bnez %[cnt], 1b\n"
      "rur.accx_0 %[acc]\n"
      : [w] "+&r"(w), [x] "+&r"(x), [m] "+&r"(m), [cnt] "+&r"(cnt),
        [acc] "=&r"(acc)
      :
      : "memory");
  *pw = w;
  return acc;
}

void s3_matvec_rows(const S3Q *q, const int8_t *xd, int sum_xq, float x_scale,
                    float *y, int r0, int r1) {
  const uint8_t *w = q->w4 + (size_t)r0 * q->stride;
  const float *sc = q->scale;
  int nc = q->n_chunks;
  int32_t bias = 8 * sum_xq;
  for (int r = r0; r < r1; r++) {
    int32_t acc = dot_i4_row(&w, xd, nc) - bias;
    y[r] = ((float)acc * sc[r]) * x_scale;
  }
}
