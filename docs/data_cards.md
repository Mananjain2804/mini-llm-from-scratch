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
- **Known caveats:** English only; web text contains some encoding damage (e.g. `’` already replaced by `�` in the
  source); educational filter skews away from conversation, fiction and code.
