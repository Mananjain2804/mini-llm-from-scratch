# Experiments

Every training run worth remembering: config, result, notes. Newest at the bottom of each section.

## Phase 0 — Shakespeare (character-level)

### E0.3 — Bigram baseline (M0.3)
- **Command:** `python -m minillm.bigram` (defaults: batch 32, block 8, AdamW lr 1e-2, 3000 iters, seed 1337)
- **Hardware:** laptop CPU, ~10 s total.
- **Params:** 4,225 (65×65 table).

| step | train loss | val loss |
|---:|---:|---:|
| 0 | 4.1744 | 4.1744 |
| 500 | 2.5343 | 2.5573 |
| 1000 | 2.4834 | 2.5161 |
| 2000 | 2.4634 | 2.4899 |
| 3000 | 2.4657 | **2.4894** |

- **Sample (300 chars):**
  ```
  Footy t busacllfllo kinghourat qu ledes3x hie velerkearthe I y
  NARICArey me fr'd nd, soth pth t y lige s tencoulf ad ded,
  ARD ea ad hean, tagrso, d LEEno ge at ver;
  ```
- **Notes:** Starts at exactly ln(65) = 4.1744 thanks to zero init. Plateaus at ~2.49 — the floor for one
  character of context. Letter-pair structure (spaces, capitalized speaker names, line breaks) is visible.
  **Baseline to beat: val 2.49.**

### E0.5a — Tiny char GPT on CPU (M0.5)
- **Command:** `python -m minillm.train configs/tiny_test.yaml`
- **Model:** 4 layers, 4 heads, d=128, context 64 → **809,856 params**. Batch 12, AdamW lr 1e-3 → 1e-4 cosine,
  warmup 100, 2000 iters (1.5M tokens), fp32, seed 1337.
- **Hardware:** laptop CPU (10 threads), **92 s** total, ~19–50k tokens/s.

| step | train | val |
|---:|---:|---:|
| 0 | 4.1702 | 4.1677 |
| 250 | 2.4375 | 2.4471 |
| 500 | 2.2748 | 2.2916 |
| 1000 | 1.9854 | 2.0389 |
| 1500 | 1.8476 | 1.9557 |
| 2000 | 1.7657 | **1.9188** |

- **Sample** (`python -m minillm.sample --ckpt=checkpoints/tiny_test/ckpt.pt --prompt=ROMEO: --temperature=0.7`):
  ```
  ROMEO:
  As priral not up that all that distering and this
  and to thou didle det shall son kind all why it
  The dear dath dusight, if do bed heard hard,
  Our in gretterforeng lood here his surven,
  ```
- **Notes:** Beats the bigram (2.49) by 0.57 nats with 3 min of CPU. It has learned verse-like line lengths,
  capitalized line starts, real short words and plausible pseudo-words. The train/val gap is small (0.15), so it's
  still underfitting; a bigger model or longer training would help. That's what `char_shakespeare.yaml` does on a GPU.

### E0.5b — 10.7M char GPT on GPU (M0.5) — *pending, needs a GPU*
- **Command:** `python -m minillm.train configs/char_shakespeare.yaml` (6 layers, 6 heads, d=384, context 256, dropout 0.2).
- **Target:** val < 1.6. Too slow for a laptop CPU (~3–5 s/step × 5000 steps). Run it in the Colab notebook (M1.3).
