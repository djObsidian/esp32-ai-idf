// ESP32-S3 PIE (vector) int4-weight x int8-activation matvec.
//
// Weights stay packed int4 in PSRAM (half the bytes of the int8 staging the
// Arduino port used - the head matvec is PSRAM-bandwidth-bound, so bytes read
// is the metric that matters). Nibbles are unpacked in 128-bit q registers:
// per 16 weight bytes (32 int4 codes) one EE.ANDQ gives the even columns, one
// shift+mask the odd columns, and two EE.VMULAS.S8.ACCX instructions do 32
// multiply-accumulates against the pre-deinterleaved int8 activations.
//
// Arithmetic is bit-identical to llm.h matvec_q8_range for single-group rows:
// codes are used unshifted (0..15) and the -8 bias is folded out afterwards,
//   dot = sum(code*xq) - 8*sum(xq),
// which is exact integer math, then y = (float)dot * group_scale * x_scale in
// the same multiplication order.
#ifndef S3_MATVEC_H
#define S3_MATVEC_H
#include <stdint.h>
#include <stddef.h>

struct QT;  /* llm.h QT (tagged typedef), kept opaque here */

typedef struct {
  const void *src;      // the QT this was staged from (hook lookup key)
  const uint8_t *w4;    // rows * stride bytes, 16-byte aligned, pad = 0x88
  const float *scale;   // rows (single group per row)
  int rows, cols, n_chunks, stride;  // stride = 16*n_chunks
} S3Q;

// Max matvec input width supported (>= max(D, F, P) rounded to 32).
#define S3_MAX_COLS 512
#define S3_MAX_CHUNKS (S3_MAX_COLS / 32)

// Stage one llm.h QT (int4 codes + fp16 scales) into PSRAM in kernel layout.
// Requires n_groups == 1. Returns the S3Q* or NULL (fallback path stays valid).
S3Q *s3_stage(const struct QT *t);
S3Q *s3_lookup(const struct QT *t);

// Quantize + deinterleave activations once per matvec into an internal SRAM
// buffer shared by both cores. Returns the buffer; sum/x_scale as documented.
const int8_t *s3_prep_act(const float *x, int cols, int n_chunks,
                          int *sum_xq, float *x_scale);

// y[r0:r1] for staged rows against a prepped activation buffer.
void s3_matvec_rows(const S3Q *q, const int8_t *xd, int sum_xq, float x_scale,
                    float *y, int r0, int r1);

#endif
