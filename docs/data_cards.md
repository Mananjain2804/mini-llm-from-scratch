# Data cards

Every dataset (and later, base model) used in this repo: source, size, license, how it's processed.

## TinyShakespeare (M0.2)
- **Source:** https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
  (compiled by Andrej Karpathy for the `char-rnn` project).
- **Content:** ~40,000 lines from Shakespeare's plays, concatenated. 1,115,394 characters, 65 unique.
- **License:** The text is Shakespeare's works — **public domain**. The `char-rnn` repository that hosts
  this file is **MIT-licensed**.
- **Processing:** `scripts/prepare_shakespeare.py` → character-level tokenization; first 90% → `train.bin`
  (1,003,854 tokens), last 10% → `val.bin` (111,540 tokens); vocabulary in `meta.json`. Not committed (gitignored).
- **Known caveats:** archaic English; speaker names in ALL CAPS dominate the capital-letter statistics.

## GPT-2 BPE tokenizer vocabulary (M1.1+)
- **Source:** OpenAI GPT-2 `encoder.json` / `vocab.bpe`, loaded via `tiktoken.get_encoding("gpt2")` (downloaded
  once from `openaipublic.blob.core.windows.net`, cached locally).
- **License:** GPT-2 code and vocabulary files are released by OpenAI under the **MIT License**
  (github.com/openai/gpt-2); `tiktoken` is MIT-licensed.
- **Use:** tokenizer for all Phase 1+ training data (vocab 50,257, padded to 50,304 in the model).

## FineWeb-Edu, `sample-10BT` subset (M1.2+)
- **Source:** Hugging Face `HuggingFaceFW/fineweb-edu`, config `sample-10BT` (~10B GPT-2 tokens, a random sample of the
  full 1.3T-token FineWeb-Edu). Streamed with `datasets` (no login needed; set `HF_TOKEN` for higher rate limits).
- **Content:** English web pages from CommonCrawl, filtered by a classifier (trained on Llama-3-70B annotations) for
  educational value. Mostly explanatory articles, lessons, encyclopedic and how-to text.
- **License:** **ODC-By 1.0** (Open Data Commons Attribution). Use is also subject to **CommonCrawl's Terms of Use**.
  Attribution: "FineWeb-Edu by Hugging Face (Lozhkov, Ben Allal, von Werra, Wolf, Penedo, 2024)".
- **Processing:** `scripts/prepare_fineweb.py` → GPT-2 BPE (tiktoken), `<|endoftext|>` (50256) prepended to each
  document, uint16 shards. Val = first tokens of the stream; train = what follows; a document overflowing a shard is
  truncated so no document spans val and train.
- **Mini version prepared locally (2026-11-18):** `--num_tokens 45000000 --val_tokens 5000000 --shard_size 25000000`
  → 47,453 docs, 50,000,000 tokens (val 5M, train 25M + 20M), ~1,054 tokens/doc, 49,517 distinct token IDs used.
  76 s on a home connection, 100 MB on disk.
- **Known caveats (FineWeb-Edu):** English only; web text contains some encoding damage (e.g. `’` already replaced by `�` in the
  source); educational filter skews away from conversation, fiction and code.

## OpenAI GPT-2 124M weights (M1.5, evaluation only)
- **Source:** Hugging Face `openai-community/gpt2` (alias `gpt2`), `model.safetensors` (~550 MB), loaded with
  `transformers` and copied into our `GPT` class (`GPT.from_pretrained`).
- **License:** **MIT** (OpenAI's GPT-2 release).
- **Use:** correctness check of `model.py` (logits must match Hugging Face's implementation) and as the reference
  row in eval tables. Not trained on or redistributed.

## HellaSwag validation set (M1.5) — ⛔ NOT USED (replaced by ARC-Easy + LAMBADA)
- **Original source:** `github.com/rowanz/hellaswag` (`data/hellaswag_val.jsonl`, 10,042 items), released under the
  MIT license by Zellers et al. (2019). Contexts come from ActivityNet captions and **wikiHow** articles.
- **Status (checked 2026-11-18):** the GitHub repository now returns 404. The GitHub API resolves it to a
  **DMCA takedown filed by wikiHow** (`github/dmca`, `2026/09/2026-09-14-wikihow.md`), which claims the wikiHow-derived
  text is an unauthorized copy of wikiHow's copyrighted articles.
- A mirror still exists on Hugging Face (`Rowan/hellaswag`, no license tag on the card, not gated), but the
  copyright claim covers the same content. **Not downloaded.**
- **Decision (2026-11-18, user):** replace it with ARC-Easy + LAMBADA (below); HellaSwag support removed from `eval.py`.

## ARC-Easy test set (M1.5)
- **Source:** Hugging Face `allenai/ai2_arc`, config `ARC-Easy`, split `test` (2,376 questions, 3-5 choices each),
  downloaded by `eval.py` through `datasets` (<1 MB, cached in the Hugging Face cache, not in this repo).
- **Creator:** Allen Institute for AI (Clark et al., 2018), grade-school science exam questions.
- **License:** **CC BY-SA 4.0** (dataset card, checked 2026-11-18). Attribution required; share-alike applies if we
  redistribute the data or derivatives. We only score models on it and publish accuracy numbers.
- **Takedown check (2026-11-18):** no GitHub DMCA notice for ARC, AI2 or `ai2_arc` in 2026.

## LAMBADA test set, OpenAI version (M1.5)
- **Source:** Hugging Face `EleutherAI/lambada_openai`, config `default`, split `test` (5,153 passages), downloaded by
  `eval.py` through `datasets` (~1.2 MB, cached). It's the LAMBADA test split as pre-processed by OpenAI for GPT-2
  (mirrors `openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl`), so our numbers compare to GPT-2's.
- **Creator:** Paperno et al. (2016). Passages come from **BookCorpus** novels (free, unpublished books from Smashwords).
- **License:** original LAMBADA: **CC BY 4.0** (`cimec/lambada` card). The OpenAI-preprocessed copy is tagged **MIT**
  ("Modified MIT", OpenAI's gpt-2 repo license) on its card. The underlying text is still the CC BY 4.0 LAMBADA data.
- **Caveat:** the text comes from novels whose authors weren't asked individually (the same kind of problem behind the
  BookCorpus controversy). LAMBADA's own authors release it under CC BY 4.0, and there is no known takedown
  (no 2026 GitHub DMCA notice mentioning LAMBADA or BookCorpus, checked 2026-11-18). Fine for scoring models; we
  don't redistribute it.
