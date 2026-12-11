"""read_jsonl must survive Unicode line separators inside strings and truncated last lines."""

import pytest

from src.utils import append_jsonl, read_jsonl


def test_unicode_line_separators_inside_strings(tmp_path):
    p = tmp_path / "x.jsonl"
    rows = [{"id": "a", "text": "line sep   nel\x85 ff\x0c vt\x0b"}, {"id": "b", "text": "ok"}]
    append_jsonl(rows, p)  # ensure_ascii=False: the separators are written raw
    assert " " in p.read_text(encoding="utf-8")
    assert read_jsonl(p) == rows


def test_truncated_last_line_skipped(tmp_path):
    p = tmp_path / "x.jsonl"
    append_jsonl([{"id": "a"}], p)
    with p.open("a", encoding="utf-8") as f:
        f.write('{"id": "b", "te')
    assert read_jsonl(p) == [{"id": "a"}]


def test_corrupt_middle_line_raises(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"id": "a"}\n{"id": \n{"id": "c"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        read_jsonl(p)


def test_blank_lines_and_missing_file(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"id": "a"}\n\n{"id": "b"}\n\n\n', encoding="utf-8")
    assert [r["id"] for r in read_jsonl(p)] == ["a", "b"]
    assert read_jsonl(tmp_path / "missing.jsonl") == []
