import json
import re

import pytest

from src.data import raw


def test_registry_is_well_formed():
    names = [s.name for s in raw.REGISTRY]
    assert len(names) == len(set(names))
    for spec in raw.REGISTRY:
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), spec.name
        assert spec.role in {"train", "eval", "train+eval"}
        assert spec.expected_rows, f"{spec.name} has no expected row counts"


def test_training_sources_are_only_gsm8k_and_math():
    train = {s.name for s in raw.REGISTRY if "train" in s.role.split("+")}
    assert train == {"gsm8k", "math"}


def test_write_jsonl_round_trips(tmp_path):
    rows = [{"a": 1, "b": [1, 2], "c": None, "d": "√ε"}, {"a": 2, "b": [], "c": "x", "d": ""}]
    path = tmp_path / "x.jsonl"
    assert raw._write_jsonl(rows, path) == 2
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == rows


# The manifest is committed to git, so its presence says nothing; look for the data itself.
@pytest.mark.skipif(
    not any(raw.DEFAULT_OUT.glob("*/*/*.jsonl")),
    reason="raw data not downloaded (run `python -m src.data.raw`)",
)
def test_downloaded_raw_data_matches_manifest():
    assert raw.verify(raw.DEFAULT_OUT) == []
