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
