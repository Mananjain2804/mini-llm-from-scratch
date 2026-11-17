"""Shared helpers used by every script: config loading, seeding, device detection, logging, checkpoints."""

import ast
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(argv=None, defaults=None):
    """Build a config dict from: defaults  <-  YAML file(s)  <-  `--key=value` CLI overrides.

    Usage:  python -m minillm.train configs/tiny_test.yaml --max_iters=100 --lr=3e-4

    Why CLI overrides? So you can tweak one knob for a quick experiment without copying a whole
    YAML file. Override values are parsed as Python literals: `100` -> int, `3e-4` -> float,
    `False` -> bool, `None` -> None; anything else (e.g. `cpu`) stays a string.

    Overriding a key that doesn't exist raises an error, so a typo like `--max_iter=100`
    fails loudly instead of being silently ignored (a classic "why didn't my change do anything" bug).

    PyYAML gotcha: inside YAML files write floats with a dot, `6.0e-4`, not `6e-4` —
    PyYAML reads `6e-4` as the *string* "6e-4".
    """
    argv = sys.argv[1:] if argv is None else argv
    cfg = dict(defaults or {})
    overrides = [a for a in argv if a.startswith("--")]

    # 1) YAML files first (positional args), so CLI overrides always win regardless of order.
    for arg in argv:
        if not arg.startswith("--"):
            cfg.update(yaml.safe_load(Path(arg).read_text(encoding="utf-8")) or {})

    # 2) Then `--key=value` overrides.
    for arg in overrides:
        key, sep, raw = arg[2:].partition("=")
        if not sep:
            raise ValueError(f"Override must look like --key=value, got: {arg}")
        if key not in cfg:
            raise KeyError(f"Unknown config key '{key}'. Known keys: {sorted(cfg)}")
        try:
            cfg[key] = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            cfg[key] = raw  # not a Python literal -> keep as plain string
    return cfg


def set_seed(seed):
    """Seed every random number generator we use, so a run is reproducible from config + seed.

    Training uses randomness in several places (weight init, batch sampling, dropout, sampling
    text). Python, NumPy and PyTorch each keep their own RNG, so all three must be seeded.
    `torch.manual_seed` also seeds every CUDA device.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    """Pick the fastest available device: NVIDIA GPU ('cuda') -> Apple GPU ('mps') -> 'cpu'."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_logger(log_file=None):
    """Return a logger that prints `HH:MM:SS | message` to the console (and to `log_file` if given)."""
    handlers = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    # force=True replaces any handlers from a previous call, so we never print each line twice.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        datefmt="%H:%M:%S", handlers=handlers, force=True)
    return logging.getLogger("minillm")


def get_rng_state():
    """Snapshot every RNG, so a resumed run continues with the exact same random stream (batches, dropout)."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, state):
    """Save atomically: write a temp file, then rename over the old checkpoint.

    Cheap cloud GPUs get preempted (killed) without warning. If that happens mid-save, a plain
    torch.save would leave a half-written, unloadable file — losing the whole run. os.replace is
    atomic: the checkpoint on disk is always either the complete old one or the complete new one.
    """
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path):
    # weights_only=False: our checkpoints also hold config + RNG states (plain Python/NumPy objects).
    # That uses pickle, which can run code — only load checkpoints you created yourself.
    return torch.load(path, map_location="cpu", weights_only=False)
