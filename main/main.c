// PLE TinyLM inference on the ESP32-S3 — ESP-IDF port.
//
// Same portable runtime/llm.h as the host golden and the Arduino sketches;
// this platform layer differs from the Arduino one in three ways:
//
//   1. Weights stay packed int4 in PSRAM (s3_matvec.c) instead of being
//      staged to int8. The output head is PSRAM-bandwidth-bound, so halving
//      the bytes read halves its floor.
//   2. Dot products are vectorized: the int4xint8 matvec uses the S3's PIE
//      128-bit SIMD (EE.VMULAS.S8.ACCX, 16 MACs/op), and the f32 dots inside
//      attention/RMSNorm go through esp-dsp (LLM_DOT_F32 hook).
//   3. A SoftAP web UI (web.c) takes free-form prompts; the BPE encoder runs
//      on device (runtime/bpe_tokenizer.h + a UTF-8 pre-tokenizer here).
//
// Model: pipeline-trained Russian jokes PLE (ple-anekdot-s0), same
// architecture as the tinystories release: D=96 L=6 H=4 F=66 P=128 V=32768.

#include <stdio.h>
#include <string.h>
#include <math.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"

#include "dsps_dotprod.h"

static inline float dot_f32_dsps(const float *a, const float *b, int n) {
  float out;
  dsps_dotprod_f32(a, b, &out, n);
  return out;
}
#define LLM_DOT_F32 dot_f32_dsps

#define LLM_INT8_ACT 1
#define LLM_PROFILE 1
#define LLM_PROFILE_NOW() esp_timer_get_time()
#include "llm.h"
#include "bpe_tokenizer.h"

#include "s3_matvec.h"
#include "app.h"
#include "generated/vocab.h"
#include "generated/tokenizer_encoder.h"

static const int N_GENERATE = 200;      // cap for the boot demo joke
static const float BOOT_TEMPERATURE = 0.85f;
static const float TOP_LOGIT_WINDOW = 7.0f;  // candidates: logit > max - window

// Golden reference from pipeline/export_ours.py (exact int4 fp32 path).
static const int GOLDEN_PROMPT[] = {1, 500, 1000, 200, 42, 777, 13, 99};
static const int GOLDEN_TOP5[] = {9, 1465, 259, 13, 268};

static Model model;
static Scratch s;
static BpeTokenizer tokenizer;
static SemaphoreHandle_t gen_mutex;

// ---- allocation ------------------------------------------------------------
static size_t psram_used = 0, sram_used = 0;

static void *ps_or_die(size_t n, const char *what) {
  void *p = heap_caps_malloc(n, MALLOC_CAP_SPIRAM);
  if (!p) {
    printf("FATAL: PSRAM alloc failed: %s (%u B)\n", what, (unsigned)n);
    while (1) vTaskDelay(1000);
  }
  psram_used += n;
  return p;
}
static void *sram_or_die(size_t n, const char *what) {
  void *p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!p) {
    printf("FATAL: SRAM alloc failed: %s (%u B)\n", what, (unsigned)n);
    while (1) vTaskDelay(1000);
  }
  sram_used += n;
  return p;
}

// ---- dual-core int4 SIMD matvec --------------------------------------------
// One worker pinned to core 1, one job at a time, task notifications both
// ways. The caller may be the boot task or the httpd task (both on core 0),
// so the return notification goes to whoever posted the job.
static TaskHandle_t worker_h;
static TaskHandle_t job_caller;
static const S3Q *job_q;
static const int8_t *job_xd;
static int job_sum, job_split;
static float job_xs;
static float *job_y;

static void worker_main(void *arg) {
  (void)arg;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    s3_matvec_rows(job_q, job_xd, job_sum, job_xs, job_y, 0, job_split);
    xTaskNotifyGive(job_caller);
  }
}

static void matvec_s3(const QT *t, const float *x, float *y) {
  const S3Q *q = s3_lookup(t);
  if (!q) { MATVEC(t, x, y); return; }
  int sum;
  float xs;
  const int8_t *xd = s3_prep_act(x, q->cols, q->n_chunks, &sum, &xs);
  if (worker_h && q->rows >= 128) {
    job_q = q; job_xd = xd; job_sum = sum; job_xs = xs; job_y = y;
    job_split = q->rows / 2;
    job_caller = xTaskGetCurrentTaskHandle();
    xTaskNotifyGive(worker_h);
    s3_matvec_rows(q, xd, sum, xs, y, job_split, q->rows);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
  } else {
    s3_matvec_rows(q, xd, sum, xs, y, 0, q->rows);
  }
}

// Exact fp32-activation matvec for the boot-time golden check.
static void matvec_exact(const QT *t, const float *x, float *y) {
  matvec_q(t, x, y);
}

// ---- vocab decode ----------------------------------------------------------
static uint32_t *voff;  // [VOCAB_N+1] built at boot from VOCAB_LEN

static void emit(int tok) {
  if (tok < 0 || tok >= VOCAB_N || tok == VOCAB_EOT_ID) return;
  fwrite(VOCAB_BLOB + voff[tok], 1, VOCAB_LEN[tok], stdout);
}

// ---- UTF-8 prompt encoding -------------------------------------------------
// runtime/bpe_tokenizer.h implements ranked byte-level BPE (btk_encode_piece)
// but only an ASCII pre-tokenizer. This mirrors the same GPT-2-style split on
// codepoints so Cyrillic prompts pre-tokenize the way the corpus did:
//   ' ?L+ | ?N+ | ?P+ | \s+(?!\S) | \s+' with L covering ASCII+Latin-ext+
// Cyrillic letters. Other scripts fall into the punctuation class, which
// still encodes valid ids, just with different boundaries than HF would pick.
static int u8_cp(const uint8_t *st, int n, int *adv) {
  uint8_t c = st[0];
  if (c < 0x80) { *adv = 1; return c; }
  if ((c & 0xE0) == 0xC0 && n >= 2) { *adv = 2; return ((c & 0x1F) << 6) | (st[1] & 0x3F); }
  if ((c & 0xF0) == 0xE0 && n >= 3) {
    *adv = 3;
    return ((c & 0x0F) << 12) | ((st[1] & 0x3F) << 6) | (st[2] & 0x3F);
  }
  if ((c & 0xF8) == 0xF0 && n >= 4) {
    *adv = 4;
    return ((c & 0x07) << 18) | ((st[1] & 0x3F) << 12) | ((st[2] & 0x3F) << 6) | (st[3] & 0x3F);
  }
  *adv = 1;
  return 0xFFFD;
}
static int cp_letter(int cp) {
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
  if (cp >= 0xC0 && cp <= 0x24F && cp != 0xD7 && cp != 0xF7) return 1;  // Latin ext
  if (cp >= 0x400 && cp <= 0x4FF) return 1;                             // Cyrillic
  return 0;
}
static int cp_digit(int cp) { return cp >= '0' && cp <= '9'; }
static int cp_space(int cp) {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
         cp == '\f' || cp == '\v';
}

// Split UTF-8 text into pre-tokens and BPE-encode each. Returns id count or <0.
static int encode_utf8(const char *text, uint16_t *out, int out_cap) {
  const uint8_t *st = (const uint8_t *)text;
  int len = (int)strlen(text);
  if (len > BTK_MAX_INPUT_BYTES) return BTK_ERR_TOO_LONG;
  uint16_t piece_ids[BTK_MAX_INPUT_BYTES];
  int pos = 0, written = 0;
  while (pos < len) {
    int start = pos, adv, cp = u8_cp(st + pos, len - pos, &adv);
    int contraction = btk_contraction_len(st + pos, len - pos);
    if (contraction) {
      pos += contraction;
    } else {
      int lead_space = 0;
      if (cp == ' ' && pos + 1 < len) {
        int a2, c2 = u8_cp(st + pos + 1, len - pos - 1, &a2);
        if (!cp_space(c2)) { lead_space = 1; pos += 1; cp = c2; adv = a2; }
      }
      if (lead_space || !cp_space(cp)) {
        int (*cls)(int) = cp_letter(cp) ? cp_letter
                        : cp_digit(cp)  ? cp_digit
                                        : NULL;  // punctuation class
        do {
          pos += adv;
          if (pos >= len) break;
          cp = u8_cp(st + pos, len - pos, &adv);
          if (cls ? !cls(cp)
                  : (cp_space(cp) || cp_letter(cp) || cp_digit(cp)))
            break;
        } while (1);
      } else {  // whitespace run; leave the last space for the next pre-token
        while (pos < len && cp_space(cp)) {
          pos += adv;
          if (pos < len) cp = u8_cp(st + pos, len - pos, &adv);
        }
        if (pos < len && pos - start > 1) pos--;
      }
    }
    int n = btk_encode_piece(&tokenizer, st + start, pos - start, piece_ids,
                             BTK_MAX_INPUT_BYTES);
    if (n < 0 || written + n > out_cap) return BTK_ERR_CAPACITY;
    memcpy(out + written, piece_ids, (size_t)n * sizeof(uint16_t));
    written += n;
  }
  return written;
}

// ---- helpers ---------------------------------------------------------------
static void copy_norms_to_sram(void) {
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim;
  const float **vecs[3 * LLM_MAX_LAYERS + 2];
  int sizes[3 * LLM_MAX_LAYERS + 2], n_vec = 0;
  vecs[n_vec] = &model.ple_proj_norm; sizes[n_vec++] = P;
  for (int l = 0; l < L; l++) {
    vecs[n_vec] = &model.attn_norm[l]; sizes[n_vec++] = D;
    vecs[n_vec] = &model.ffn_norm[l];  sizes[n_vec++] = D;
    vecs[n_vec] = &model.ple_norm[l];  sizes[n_vec++] = D;
  }
  vecs[n_vec] = &model.out_norm; sizes[n_vec++] = D;
  for (int i = 0; i < n_vec; i++) {
    size_t bytes = (size_t)sizes[i] * sizeof(float);
    void *dst = sram_or_die(bytes, "norm vector");
    memcpy(dst, *vecs[i], bytes);
    *vecs[i] = (const float *)dst;
  }
  printf("norms  -> SRAM   %d vectors\n", n_vec);
}

static void alloc_scratch(void) {
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  s.x      = sram_or_die((size_t)D * 4, "x");
  s.h      = sram_or_die((size_t)(F > D ? F : D) * 4, "h");
  s.qkv    = sram_or_die((size_t)3 * D * 4, "qkv");
  s.att    = sram_or_die((size_t)D * 4, "att");
  s.g1     = sram_or_die((size_t)F * 4, "g1");
  s.g2     = sram_or_die((size_t)(P > F ? P : F) * 4, "g2");
  s.ple    = sram_or_die((size_t)L * P * 4, "ple");
  s.tmpP   = sram_or_die((size_t)L * P * 4, "tmpP");
  s.trow   = sram_or_die((size_t)L * P * 4, "trow");
  s.scores = sram_or_die((size_t)S * 4, "scores");
  s.logits = ps_or_die((size_t)model.out_vocab * 4, "logits");
  s.kcache = ps_or_die((size_t)L * S * D * 4, "kcache");
  s.vcache = ps_or_die((size_t)L * S * D * 4, "vcache");
}

// Stage every per-position tensor plus the output head as aligned int4.
static int stage_all(void) {
  QT *list[2 + 7 * LLM_MAX_LAYERS];
  int n = 0;
  list[n++] = &model.ple_model_proj;
  for (int l = 0; l < model.c.n_layers; l++) {
    list[n++] = &model.qkv[l];   list[n++] = &model.attn_proj[l];
    list[n++] = &model.gate[l];  list[n++] = &model.up[l];
    list[n++] = &model.down[l];  list[n++] = &model.ple_gate[l];
    list[n++] = &model.ple_proj[l];
  }
  list[n++] = &model.out_head;
  int got = 0;
  size_t before = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  for (int i = 0; i < n; i++)
    if (s3_stage(list[i])) got++;
  size_t after = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  printf("weights-> PSRAM  %d/%d tensors int4+f32 scales, %.2f MB\n",
         got, n, (before - after) / 1048576.0);
  return got == n ? 0 : -1;
}

// ---- sampling --------------------------------------------------------------
static uint32_t rng_state = 0x2A5F17u;
static inline float rng_uniform(void) {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 17;
  rng_state ^= rng_state << 5;
  return (rng_state >> 8) * (1.0f / 16777216.0f);
}

// Temperature sampling over the near-max logits (greedy at temperature 0).
static int sample(const float *logits, int n, float temperature) {
  int best = 0;
  float maxv = logits[0];
  for (int v = 1; v < n; v++)
    if (logits[v] > maxv) { maxv = logits[v]; best = v; }
  if (temperature <= 0.f) return best;
  static int cand[1024];
  static float p[1024];
  int nc = 0;
  float cut = maxv - TOP_LOGIT_WINDOW;
  for (int v = 0; v < n && nc < 1024; v++)
    if (logits[v] > cut) { cand[nc] = v; p[nc++] = logits[v]; }
  float denom = 0.f;
  for (int i = 0; i < nc; i++) {
    p[i] = expf((p[i] - maxv) / temperature);
    denom += p[i];
  }
  float r = rng_uniform() * denom, acc = 0.f;
  for (int i = 0; i < nc; i++) {
    acc += p[i];
    if (r <= acc) return cand[i];
  }
  return best;
}

// ---- web generation entry point (called from the httpd task, core 0) -------
int generate_for_web(const char *prompt, float temperature, int max_tokens,
                     token_sink sink, void *ctx, char *stats, size_t stats_cap) {
  if (xSemaphoreTake(gen_mutex, pdMS_TO_TICKS(200)) != pdTRUE) return -1;
  rng_state = esp_random() | 1u;
  if (temperature < 0.f) temperature = 0.f;
  if (temperature > 2.f) temperature = 2.f;
  int S = model.c.seq_len;
  if (max_tokens < 1 || max_tokens > S - 2) max_tokens = S - 2;

  uint16_t pids[192];
  int np = encode_utf8(prompt, pids, 192);
  if (np < 0) np = 0;                    // unencodable prompt -> free-run
  if (np > S - 8) np = S - 8;            // leave room to actually generate

  int pos = 0;
  llm_forward(&model, VOCAB_EOT_ID, pos++, &s);   // document start
  for (int i = 0; i < np; i++) {
    llm_forward(&model, pids[i], pos++, &s);
    if ((i & 15) == 15) vTaskDelay(1);
  }

  int decoded = 0;
  int64_t decode_us = 0;
  for (int step = 0; step < max_tokens && pos < S; step++) {
    int tok = sample(s.logits, model.out_vocab, temperature);
    if (tok == VOCAB_EOT_ID) break;
    if (tok < VOCAB_N) sink(VOCAB_BLOB + voff[tok], VOCAB_LEN[tok], ctx);
    int64_t d0 = esp_timer_get_time();
    llm_forward(&model, tok, pos++, &s);
    decode_us += esp_timer_get_time() - d0;
    decoded++;
    if ((step & 15) == 15) vTaskDelay(1);
  }
  if (stats && stats_cap) {
    snprintf(stats, stats_cap, "%d ток. | %.1f ток/с | %.1f мс/токен",
             decoded, decoded ? decoded * 1e6 / (double)decode_us : 0.0,
             decoded ? decode_us / 1000.0 / decoded : 0.0);
  }
  xSemaphoreGive(gen_mutex);
  return 0;
}

// ---- app -------------------------------------------------------------------
void app_main(void) {
  vTaskDelay(pdMS_TO_TICKS(500));
  printf("\n=== ESP32-S3 PLE TinyLM (ESP-IDF + S3 SIMD) ===\n");

  const esp_partition_t *part = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) { printf("model partition not found\n"); return; }
  const void *base;
  esp_partition_mmap_handle_t h;
  esp_err_t err = esp_partition_mmap(part, 0, part->size,
                                     ESP_PARTITION_MMAP_DATA, &base, &h);
  if (err != ESP_OK) { printf("mmap failed: %d\n", err); return; }

  int rc = llm_load((const uint8_t *)base, &model);
  if (rc) { printf("llm_load failed: %d\n", rc); return; }
  Cfg *c = &model.c;
  printf("model: Vin=%d Vout=%d D=%d L=%d H=%d F=%d P=%d (mapped %.1f MB)\n",
         c->vocab, model.out_vocab, c->dim, c->n_layers, c->n_heads,
         c->ffn, c->ple_dim, part->size / 1e6);

  if (VOCAB_N != model.out_vocab) {
    printf("FATAL: tokenizer/model mismatch: vocab.h %d, model %d\n",
           VOCAB_N, model.out_vocab);
    return;
  }
  voff = ps_or_die((size_t)(VOCAB_N + 1) * 4, "vocab offsets");
  voff[0] = 0;
  for (int i = 0; i < VOCAB_N; i++) voff[i + 1] = voff[i] + VOCAB_LEN[i];
  if (voff[VOCAB_N] != VOCAB_BLOB_BYTES) { printf("FATAL: vocab blob mismatch\n"); return; }

  if (bpe_tokenizer_load(TOKENIZER_ENCODER_ASSET, TOKENIZER_ENCODER_ASSET_SIZE,
                         &tokenizer)) {
    printf("FATAL: BTK1 encoder asset rejected\n");
    return;
  }

  alloc_scratch();
  copy_norms_to_sram();
  if (stage_all()) { printf("FATAL: int4 staging incomplete\n"); return; }

  if (xTaskCreatePinnedToCore(worker_main, "mv", 4096, NULL,
                              configMAX_PRIORITIES - 2, &worker_h, 1) != pdPASS) {
    worker_h = NULL;
    printf("dual-core worker failed; running single core\n");
  }

  printf("free: sram %.0f KB | psram %.2f MB\n",
         heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024.0,
         heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1048576.0);

  // ---- golden check (exact fp32 path, must match export_ours.py) ----
  model.layer_matvec = matvec_exact;
  model.head_matvec = matvec_exact;
  {
    int n_p = sizeof(GOLDEN_PROMPT) / sizeof(int);
    for (int i = 0; i < n_p; i++)
      llm_forward(&model, GOLDEN_PROMPT[i], i, &s);
    int top[5] = {0};
    for (int k = 0; k < 5; k++) {
      float bv = -1e30f; int bi = -1;
      for (int v = 0; v < model.out_vocab; v++) {
        int skip = 0;
        for (int j = 0; j < k; j++) if (top[j] == v) skip = 1;
        if (!skip && s.logits[v] > bv) { bv = s.logits[v]; bi = v; }
      }
      top[k] = bi;
    }
    int ok = 1;
    for (int k = 0; k < 5; k++) if (top[k] != GOLDEN_TOP5[k]) ok = 0;
    printf("golden: top5 = [%d %d %d %d %d]  expect [%d %d %d %d %d]  %s\n",
           top[0], top[1], top[2], top[3], top[4],
           GOLDEN_TOP5[0], GOLDEN_TOP5[1], GOLDEN_TOP5[2], GOLDEN_TOP5[3],
           GOLDEN_TOP5[4], ok ? "OK" : "MISMATCH");
  }

  // ---- SIMD kernel parity: must be bit-identical to scalar matvec_q8 ----
  {
    float *y_simd = ps_or_die((size_t)model.out_vocab * 4, "selftest");
    int D = model.c.dim;
    for (int i = 0; i < D; i++) s.h[i] = sinf(0.37f * i + 1.f);
    const QT *tests[3] = {&model.qkv[0], &model.down[2], &model.out_head};
    const char *names[3] = {"qkv0", "down2", "head"};
    for (int ti = 0; ti < 3; ti++) {
      const QT *t = tests[ti];
      const S3Q *q = s3_lookup(t);
      int sum; float xs;
      const int8_t *xd = s3_prep_act(s.h, q->cols, q->n_chunks, &sum, &xs);
      s3_matvec_rows(q, xd, sum, xs, y_simd, 0, t->rows);
      matvec_q8(t, s.h, s.logits);
      float md = 0.f;
      for (int r = 0; r < t->rows; r++) {
        float d = fabsf(y_simd[r] - s.logits[r]);
        if (d > md) md = d;
      }
      printf("simd parity %-5s rows=%-5d max|diff|=%.9f %s\n", names[ti],
             t->rows, md, md == 0.f ? "OK" : "FAIL");
    }
    heap_caps_free(y_simd);
    psram_used -= (size_t)model.out_vocab * 4;
  }

  model.layer_matvec = matvec_s3;
  model.head_matvec = matvec_s3;
  gen_mutex = xSemaphoreCreateMutex();

  // ---- one boot demo joke to serial (benchmark) ----
  {
    llm_profile_reset(&s);
    int pos = 0, decoded = 0;
    int64_t decode_us = 0;
    printf("\n--- анекдот (boot) ---\n");
    llm_forward(&model, VOCAB_EOT_ID, pos++, &s);
    for (int step = 0; step < N_GENERATE && pos < model.c.seq_len; step++) {
      int tok = sample(s.logits, model.out_vocab, BOOT_TEMPERATURE);
      if (tok == VOCAB_EOT_ID) break;
      emit(tok);
      fflush(stdout);
      int64_t d0 = esp_timer_get_time();
      llm_forward(&model, tok, pos++, &s);
      decode_us += esp_timer_get_time() - d0;
      decoded++;
      if ((step & 15) == 15) vTaskDelay(1);
    }
    printf("\n[%d tok | compute %.1f ms/tok", decoded,
           decoded ? decode_us / 1000.0 / decoded : 0.0);
    if (s.profile.calls) {
      float n = (float)s.profile.calls * 1000.f;
      printf(" | in %.1f attn %.1f ffn %.1f ple %.1f head %.1f",
             s.profile.input_us / n, s.profile.attn_us / n,
             s.profile.ffn_us / n, s.profile.ple_us / n,
             s.profile.head_us / n);
    }
    printf("]\n\n");
  }

  web_start();  // SoftAP + HTTP UI; generation now runs on demand
}
