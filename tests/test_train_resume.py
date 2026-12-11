"""Tests for the resume logic in src/train_sft.py (no GPU, TRL or model needed)."""

from src.train_sft import DONE_MARKER, last_good_checkpoint, main


def _ckpt(tmp, step, *, weights=True, state=True, optim=True):
    d = tmp / f"checkpoint-{step}"
    d.mkdir(parents=True)
    if weights:
        (d / "model.safetensors").write_bytes(b"x")
    if state:
        (d / "trainer_state.json").write_text("{}")
    if optim:
        (d / "optimizer.pt").write_bytes(b"x")
    return d


def test_last_good_checkpoint_picks_newest_complete(tmp_path):
    assert last_good_checkpoint(tmp_path) is None
    _ckpt(tmp_path, 9)
    good = _ckpt(tmp_path, 10)
    _ckpt(tmp_path, 11, state=False)          # killed mid-save: no trainer_state.json
    (tmp_path / "checkpoint-junk").mkdir()    # ignored
    assert last_good_checkpoint(tmp_path) == good
    assert last_good_checkpoint(tmp_path).name == "checkpoint-10"  # numeric, not lexicographic order
    _ckpt(tmp_path, 100)
    assert last_good_checkpoint(tmp_path).name == "checkpoint-100"


def test_finished_run_exits_without_loading_anything(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_OUT", str(tmp_path))
    out = tmp_path / "ckpts" / "0.5b_long_seed0"
    out.mkdir(parents=True)
    (out / DONE_MARKER).write_text("done\n")
    # would fail (no data, no TRL in the test env) if it tried to train
    assert main(["--condition", "long", "--student", "0.5b", "--seed", "0"]) == 0
