// Interface between the inference owner (main.c) and the web layer (web.c).
#ifndef APP_H
#define APP_H
#include <stdint.h>
#include <stddef.h>

// Streams generated token bytes to the caller as they are produced.
typedef void (*token_sink)(const uint8_t *bytes, int len, void *ctx);

// Encode an UTF-8 prompt, prime the model, sample until <|endoftext|> or
// max_tokens, pushing each token's bytes into sink. Writes a short stats line
// into stats. Returns 0, or -1 if a generation is already running.
int generate_for_web(const char *prompt_utf8, float temperature, int max_tokens,
                     token_sink sink, void *sink_ctx,
                     char *stats, size_t stats_cap);

// SoftAP + HTTP server (web.c). Call once after the model is ready.
void web_start(void);

#endif
