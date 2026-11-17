import pytest
import torch

from minillm.utils import get_device, load_config, set_seed


def test_load_config_yaml_then_overrides(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("max_iters: 5000\nlr: 6.0e-4\ndevice: auto\ncompile: true\n")

    # Override placed *before* the file still wins: YAML is applied first, overrides second.
    cfg = load_config(["--max_iters=100", str(cfg_file), "--lr=3e-4", "--device=cpu", "--compile=False"])
    assert cfg == {"max_iters": 100, "lr": 3e-4, "device": "cpu", "compile": False}

    with pytest.raises(KeyError):  # typo'd key must fail loudly
        load_config([str(cfg_file), "--max_iter=100"])
    with pytest.raises(ValueError):  # missing '='
        load_config([str(cfg_file), "--max_iters"])


def test_set_seed_is_reproducible():
    set_seed(1337)
    a = torch.randn(3)
    set_seed(1337)
    assert torch.equal(a, torch.randn(3))
    assert get_device() in {"cuda", "mps", "cpu"}
