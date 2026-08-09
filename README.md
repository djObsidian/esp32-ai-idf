# esp32-ai-idf — PLE TinyLM on ESP-IDF with ESP32-S3 SIMD

ESP-IDF port of [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) — a
28.9M-parameter Per-Layer-Embeddings language model running fully on an
ESP32-S3 — rewritten off Arduino and accelerated ~3× with the S3's vector
instructions and [esp-dsp](https://github.com/espressif/esp-dsp).

This is **not a fork**: the upstream project is the model architecture,
training/export pipeline and an Arduino runtime; this repo is a standalone
firmware that vendors its portable inference header (`runtime/llm.h`, MIT)
and replaces the whole platform layer. All credit for PLE-on-a-microcontroller
goes to the original project.

Demo model here is trained on a Russian jokes corpus (анекдоты), same
architecture as upstream's TinyStories release: D=96, 6 layers, 4 heads,
FFN 66, PLE 128, vocab 32768, 14.9 MB at int4.

## Speed (ESP32-S3 N16R8, 240 MHz, octal PSRAM 80 MHz)

| | upstream Arduino runtime | this port |
|---|---:|---:|
| compute ms/token | 94.9 | **30–40** |
| end-to-end tok/s | 9.88 | **22–31** |
| output head ms/tok | 57.6 | 21.8 |
| attention ms/tok | 20.5 | 3–13 (grows with context) |
| FFN / PLE / input ms/tok | 6.5 / 6.4 / 2.2 | 2.0 / 2.3 / 0.7 |

Where it comes from:

1. **Weights stay packed int4 in PSRAM** (upstream staged them to int8).
   The output head is PSRAM-bandwidth-bound — 9.88 tok/s was mostly the
   ~60 MB/s PSRAM bus reading 2.43 MB of int8 head weights per token —
   so halving bytes read halves that floor. Nibbles are unpacked
   in-register, for free.
2. **PIE SIMD int4×int8 matvec** (`main/s3_matvec.c`): per 16 weight bytes
   (32 int4 codes) one `EE.ANDQ` yields the even columns, one shift+`EE.ANDQ`
   the odd ones, and two `EE.VMULAS.S8.ACCX` do 32 MACs. The −8 code bias is
   folded out as `dot = Σ code·xq − 8·Σ xq`, exact integer math — the kernel
   is **bit-identical** to the scalar reference and parity-checked against it
   on every boot (including all 32768 head rows).
3. **esp-dsp** `dsps_dotprod_f32` for the f32 dots in attention and RMSNorm,
   through a small `LLM_DOT_F32` hook added to the vendored `llm.h`.
4. Dual-core row split for matvecs ≥128 rows (as upstream), with the SIMD
   worker pinned to core 1.

Boot also re-derives the exported golden logits over the exact fp32 path and
checks the top-5 token ids, so a bad flash or a broken port fails loudly.

## Web UI

The board brings up an open WiFi AP **`anekdoty`**; open `http://192.168.4.1/`,
type the start of a joke (or nothing) and watch tokens stream in. Prompts are
BPE-encoded **on the device**: upstream's `bpe_tokenizer.h` does the ranked
byte-level merges, and `main.c` adds a UTF-8 (Cyrillic-aware) pre-tokenizer in
place of its ASCII-only splitter. `POST /gen?temp=0.85` with the prompt as the
body streams back `text/plain` chunks; a NUL byte separates the text from a
final stats line.

## Building

Needs ESP-IDF ≥ 5 (developed on v6.0.1) and an ESP32-S3 with ≥16 MB flash and
8 MB PSRAM. Generated headers and the model binary are produced from a trained
checkpoint + its `tokenizer.json` (see upstream for training):

```sh
cd tools
python export_model.py --checkpoint ple-xxx.pt --tokenizer tokenizer.json --out-dir ../artifacts
python generate_vocab.py   --tokenizer tokenizer.json
python generate_encoder.py --tokenizer tokenizer.json
```

Then the firmware:

```sh
idf.py set-target esp32s3
idf.py build flash
esptool.py write_flash 0x1B0000 ../artifacts/model.bin   # model partition
```

On Windows use `.\build_win.ps1 -Port COM12 -Flash -FlashModel` — it stages
the sources to an ASCII path first (the xtensa toolchain cannot open files
under non-ASCII paths).

If your model differs, update `GOLDEN_PROMPT`/`GOLDEN_TOP5` in `main/main.c`
with the ids `export_model.py` prints.

## Layout

```
main/           firmware: main.c (platform+generation), web.c (AP + httpd),
                s3_matvec.[ch] (PIE SIMD int4 kernel)
runtime/        vendored from upstream esp32-ai (MIT):
                llm.h  (+ LLM_DOT_F32 hook, tagged QT struct)
                bpe_tokenizer.h  (unmodified)
tools/          export + header generators (model.py vendored from upstream)
```

## Credit

- [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) — the original
  project: PLE architecture on a microcontroller memory hierarchy, training
  pipeline, portable C runtime this port builds on. MIT.
- Per-Layer Embeddings — Google's design from
  [Gemma 3n](https://ai.google.dev/gemma/docs/gemma-3n).
- [espressif/esp-dsp](https://github.com/espressif/esp-dsp) — f32 dot products.
