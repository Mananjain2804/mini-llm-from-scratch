# Phase 3 — domain model (Path B)

## M3.1 — options (research 2026-11-19, decision pending)

Constraints:
- **Compute:** free Kaggle/Colab T4s (16 GB, no bf16, so fp16), ~30 GPU-h/week.
- **Phase 4:** must quantize to GGUF and run on the laptop CPU, so smaller is better (≤ 4–8B).
- **Publishing:** must be allowed to publish the fine-tune, so the base model's license has to allow it.

### Base model (fresh check; all open-weight)

| Model | Sizes | Released | License | QLoRA on a free T4? | Notes |
|---|---|---|---|---|---|
| **Gemma 4** | E2B, E4B (also 26B-A4B MoE, 31B) | Apr 2026 | **Apache 2.0** (first Gemma under Apache) | E2B: LoRA in 8–10 GB. E4B: LoRA needs 17 GB, so QLoRA (Unsloth recommends E4B QLoRA over E2B LoRA) | 140 languages (good Hindi). Official Unsloth notebooks. On Ollama |
| Qwen3.5 | 0.8B, 2B, 4B, 9B | Mar 2026 | Apache 2.0 | **QLoRA not recommended** by Unsloth ("higher than normal quantization differences"). bf16 LoRA: 2B 5 GB, 4B 10 GB, 9B 22 GB | Needs transformers v5. Hybrid Mamba kernels are slow to compile on T4 |
| Qwen3 | 0.6B–8B (+ larger) | 2025 | Apache 2.0 | Yes, well-trodden (Unsloth T4 notebooks) | 119 languages. Mature tooling. Older |
| Ministral 3 | 3B, 8B | Dec 2025 | Apache 2.0 | Yes (3B easily, 8B in 4-bit) | Base, instruct and reasoning variants. Image input |
| Llama 3.2 / 3.1 | 1B, 3B / 8B | 2024 | Llama Community License | Yes | Not Apache: "Built with Llama" attribution, name must start with "Llama", acceptable-use policy |
| Sarvam | 30B, 105B (2026); 2B (2024) | | 30B/105B Apache 2.0 | No (too big for a T4) | Best Indic coverage, but out of reach on free GPUs |
| Newer (Nov 2026) | OVH Olala-mini 7B-A1B (MoE), SenseNova Loop-9B, LFM3-1.7B | Nov 2026 | Olala: Apache 2.0 | Unknown (days old, no Unsloth support yet) | Too new to rely on |

**Recommendation: Gemma 4 E4B with QLoRA**, falling back to E2B with LoRA if E4B doesn't fit a T4.
- Apache 2.0, current, strong multilingual (Hindi), and an official Unsloth path.
- Ollama/GGUF ready for Phase 4. E4B in 4-bit is small enough for the laptop CPU.
- **Comparison model:** Qwen3-4B (QLoRA-friendly). Avoid Qwen3.5 on T4s (no QLoRA, slow kernels) and Llama (license strings).

### Niche options

| | Option | Data (license) | Held-out eval | RAG corpus (M3.4) | Pros | Cons | M3.2 effort |
|---|---|---|---|---|---|---|---|
| A | **Hindi assistant** | AI4Bharat IndicAlign-Instruct (CC BY 4.0, large, 15 Indic languages) | MILU Hindi: 14,837 exam MCQs, 8 domains (CC BY 4.0; gated, needs an HF login) | weak fit (Hindi Wikipedia?) | Most data; clear real need | Gemma 4 is already good at Hindi, so beating it is hard. MILU tests knowledge, which instruction tuning barely moves. RAG part is artificial | ~1 day |
| B | **Farm advisor (Indian agriculture)** | Kisan Call Centre transcripts: ~40M real farmer queries + answers, 2006–now, by district/month/crop (data.gov.in; open-data licence (GODL) reported but not yet verified; download needs a data.gov.in API key) | later-year queries held out | ICAR crop advisories / package-of-practices docs | Real-world, India-specific. Base models don't know local practice. Natural RAG comparison | Short, noisy answers (Hinglish, typos) → heavy cleaning. Free-text answers need a judge. Pesticide-dose advice needs a disclaimer | ~2–3 days |
| C | **College/course assistant** | your syllabus, notes, past papers (yours/your college's; can't be published) | questions from past papers | the same notes | Personally useful; RAG shines | Small data → fine-tune gains limited; Q&A must be generated synthetically; depends on you collecting documents; data can't go public | 2–5 days (on you) |
| D | **Indian criminal law (BNS / BNSS / BSA 2023 + Constitution)** | Official statute text (India Code; government text, reproducible). The official IPC→BNS correspondence table. Some HF legal QA sets (mixed: Apache / MIT / CC BY-NC; check each) | **exact-answer questions**: "Which BNS section replaces IPC 302?" → "103". Plus section-content QA | the statute text itself | **Easiest to measure** (exact match, no judge). Clean public source. Base models trained mostly on IPC-era text often get the new code wrong → room to beat the base. Ideal RAG vs fine-tune study | Small corpus (~1,500 sections), so Q&A comes from templates + generation. Legal-advice disclaimer. Community datasets uneven | ~1.5–2 days |

**Recommendation: D (Indian criminal law).**
- It best fits the Phase 3 acceptance test: "measurably better than its base" can be scored by exact match, with no LLM judge and no API cost.
- The RAG comparison (M3.4) is natural.
- The new codes took effect on 1 July 2024, so the gap between base and fine-tuned/RAG should be real.
- **Runner-up: B (agriculture)**, the most impactful and data-rich, but slower to clean and harder to score.
- **Bilingual variant:** A can be combined with B or D (Hindi questions and answers).
