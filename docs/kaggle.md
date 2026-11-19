# Running on Kaggle from the command line

Free Kaggle: 2× T4, ~30 GPU-hours/week, 12 h max per run. `notebooks/kaggle_train_124m.ipynb` does the work; these
commands push and follow it from the laptop with the official Kaggle CLI (`pip install kaggle`, not in requirements.txt:
it's a tool, not a dependency of the code). `<user>` = your Kaggle username.

```bash
kaggle auth login            # once: signs in through the browser (no token file to handle)
kaggle quota                 # GPU hours left this week
```

**1. Code → private dataset** (once, and again after code changes: `kaggle datasets version -p <dir> -m "msg"`)
```bash
git archive --format=zip -o <dir>/minillm_code.zip HEAD
# <dir>/dataset-metadata.json: {"title": "minillm-code", "id": "<user>/minillm-code", "licenses": [{"name": "other"}]}
kaggle datasets create -p <dir>          # private unless --public
```

**2. Notebook → run** (each push = one new version = one session, "Save & Run All")
```bash
# <dir2>/ has kaggle_train_124m.ipynb and kernel-metadata.json:
# {"id": "<user>/minillm-gpt2-124m", "title": "minillm-gpt2-124m", "code_file": "kaggle_train_124m.ipynb",
#  "language": "python", "kernel_type": "notebook", "is_private": true, "enable_gpu": true, "enable_internet": true,
#  "dataset_sources": ["<user>/minillm-code"], "kernel_sources": [], "competition_sources": []}
kaggle kernels push -p <dir2> --accelerator NvidiaTeslaT4      # NvidiaTeslaT4 = "GPU T4 x2"
```
Session 2 onward: put the notebook itself in `"kernel_sources": ["<user>/minillm-gpt2-124m"]` so the previous version's
output (the checkpoint) is mounted under `/kaggle/input`, then push again. The notebook resumes from the newest
checkpoint among its inputs and stops with an error if there is none (unless `FIRST_SESSION = True`). A cancelled
version has no output, so also attach a checkpoint you know exists. Upload it as a private dataset (folder with `ckpt.pt`,
`log.csv`, `train.log`) and list it in `dataset_sources`.

**Data without the GPU:** `notebooks/kaggle_prepare_data.ipynb` prepares the 2.5B tokens on a CPU-only notebook
(`"enable_gpu": false`, push without `--accelerator`; no GPU quota, ~20 min at ~2.25M tokens/s) and keeps them as its
output. Add `"<user>/minillm-fineweb-data"` to the training notebook's `kernel_sources` and it skips its own data prep.

**3. Follow it**
```bash
kaggle kernels status <user>/minillm-gpt2-124m
kaggle kernels output <user>/minillm-gpt2-124m -p <out> --file-pattern "log\.csv|\.log$"   # logs only, not the 6 GB
```

**Gotchas we hit (2026-11-18)**
- **Windows:** `kaggle datasets create -p some/folder` fails (the CLI builds a temp-file name from the folder path).
  `cd` into the folder and use `-p .` (same for `kernels push`).
- **"GPUs: 0 | internet: False"** in the first cell (and `torch ...+cpu`): Kaggle ran the notebook on its CPU image even
  though `kernel-metadata.json` and the stored settings said GPU + internet. That's the account not being allowed GPUs
  (phone verification). The first account's verification apparently didn't take effect for notebook runs (cause not
  pinned down); a second, phone-verified account worked at once.
  The first cell checks this, so such a run fails in ~15 s and costs no GPU quota.
- Logs: `kaggle kernels logs -f <user>/<kernel>` streams the live log (it replays from the start); without `-f` it
  returns nothing until the run ends. The live log is **capped at ~1 MB**: session 1's data-prep progress bar filled it,
  so training lines weren't visible live (the notebook now sends the prep output to `/tmp/prep.log`). The real record is `log.csv` / `train.log` in the output, downloadable when
  the session ends: `kaggle kernels output <user>/<kernel> -p <dir> --file-pattern "log\.csv|train\.log"`.
- **Sign-in for long runs:** the browser sign-in (`kaggle auth login`) stopped working after ~3 h ("Authentication
  required" / "Permission 'kernels.get' was denied") and didn't renew itself. For unattended overnight watching use an
  API token from kaggle.com/settings/api saved as `~/.kaggle/access_token` (paste it into a hidden prompt, never into
  a chat or a commit). The Kaggle run itself is unaffected when the laptop loses access.
- Measured on Kaggle (2× T4): FineWeb-Edu prep ~2.9M tokens/s (2.5B tokens in ~15 min, not hours).
- **A run still going at 12 h is cancelled and keeps NO output** (status `CANCEL_ACKNOWLEDGED`, `kernels files` empty).
  The first 124M session was lost that way: training was set to stop at 11 h, but the session (probably saving its
  6.5 GB output) ran past 12 h. Now only the checkpoint (~1.5 GB) is output, the data is re-prepared in `/tmp` each
  session (`/tmp` has TBs free), and training stops at 10 h.
- **The data prep finished but never exited (2026-11-19):** the shards and `meta.json` were written, then the process
  hung for hours because the HF streaming reader still had a download in flight at exit. It took session 2 (no
  training, GPU quota spent) and the first data notebook (no output) with it. The script now ends with `os._exit(0)`,
  and both notebooks give the prep a 1 h timeout.
