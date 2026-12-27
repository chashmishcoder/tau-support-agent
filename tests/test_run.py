from pathlib import Path

import pytest

from tau_support.run import load_config

CONFIGS = Path(__file__).parent.parent / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_configs_load(path):
    assert load_config(path)["run"]["save_to"] == path.stem


def test_test_split_needs_an_explicit_flag(tmp_path):
    path = tmp_path / "x.yaml"
    path.write_text("run: {task_split_name: test}\njudge: {model: m}\n")
    with pytest.raises(ValueError, match="final"):
        load_config(path)
