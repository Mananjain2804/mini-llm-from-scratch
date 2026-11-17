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
