import json
import os
from pathlib import Path
from unittest.mock import patch
from typing import Any

from headroom.subscription.models import WindowTokens
from headroom.subscription.session_tracking import (
    get_model_weight,
    find_transcript_files,
    _walk_jsonl,
    _read_transcript_lines,
    _add_usage_to_tokens,
    compute_window_tokens,
    DEFAULT_MODEL_WEIGHT,
    MODEL_FAMILY_WEIGHTS,
    _MAX_FILE_BYTES,
)

def test_get_model_weight():
    # Exact matches
    assert get_model_weight("opus") == MODEL_FAMILY_WEIGHTS["opus"]
    assert get_model_weight("sonnet") == MODEL_FAMILY_WEIGHTS["sonnet"]
    assert get_model_weight("haiku") == MODEL_FAMILY_WEIGHTS["haiku"]

    # Partial matches within strings using word boundaries
    assert get_model_weight("claude-3-opus-20240229") == MODEL_FAMILY_WEIGHTS["opus"]
    assert get_model_weight("claude-3-5-sonnet-20241022") == MODEL_FAMILY_WEIGHTS["sonnet"]
    assert get_model_weight("claude-3-5-haiku-20241022") == MODEL_FAMILY_WEIGHTS["haiku"]

    # Case insensitive
    assert get_model_weight("CLAUDE-3-OPUS") == MODEL_FAMILY_WEIGHTS["opus"]

    # Unknown models
    assert get_model_weight("unknown-model") == DEFAULT_MODEL_WEIGHT
    assert get_model_weight("gpt-4") == DEFAULT_MODEL_WEIGHT

def test_add_usage_to_tokens():
    dest = WindowTokens()

    # Test adding basic usage
    usage1: dict[str, Any] = {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read_input_tokens": 200,
    }
    _add_usage_to_tokens(dest, usage1)

    assert dest.input == 100
    assert dest.output == 50
    assert dest.cache_reads == 200
    assert dest.cache_writes_5m == 0
    assert dest.cache_writes_1h == 0
    assert dest.cache_writes_total == 0

    # Test adding empty usage
    _add_usage_to_tokens(dest, {})
    assert dest.input == 100
    assert dest.output == 50

    # Test adding usage with cache_creation
    usage2: dict[str, Any] = {
        "input_tokens": 10,
        "cache_creation": {
            "ephemeral_5m_input_tokens": 20,
            "ephemeral_1h_input_tokens": 30
        }
    }
    _add_usage_to_tokens(dest, usage2)

    assert dest.input == 110
    assert dest.cache_writes_5m == 20
    assert dest.cache_writes_1h == 30
    assert dest.cache_writes_total == 50

    # Test explicit total cache writes
    usage3: dict[str, Any] = {
        "cache_creation_input_tokens": 100,
        "cache_creation": {
            "ephemeral_5m_input_tokens": 20,
        }
    }
    _add_usage_to_tokens(dest, usage3)

    assert dest.cache_writes_5m == 40
    assert dest.cache_writes_1h == 30
    assert dest.cache_writes_total == 150

def test_walk_jsonl(tmp_path: Path):
    d1 = tmp_path / "dir1"
    d1.mkdir()
    f1 = d1 / "file1.jsonl"
    f1.write_text("{}")
    f2 = d1 / "file2.json"
    f2.write_text("{}")

    d2 = d1 / "dir2"
    d2.mkdir()
    f3 = d2 / "file3.jsonl"
    f3.write_text("{}")

    results: list[Path] = []
    _walk_jsonl(tmp_path, results)

    assert len(results) == 2
    assert set(results) == {f1, f3}

@patch("headroom.subscription.session_tracking._claude_config_dir")
def test_find_transcript_files(mock_dir, tmp_path: Path):
    mock_dir.return_value = tmp_path
    projects = tmp_path / "projects"
    projects.mkdir()

    f1 = projects / "test.jsonl"
    f1.write_text("")

    files = find_transcript_files()
    assert len(files) == 1
    assert files[0] == f1

def test_read_transcript_lines(tmp_path: Path):
    # Test normal read
    f = tmp_path / "test.jsonl"
    f.write_text('{"a": 1}\n{"b": 2}\n')
    lines = _read_transcript_lines(f)
    assert len(lines) == 2
    assert lines[0] == '{"a": 1}'
    assert lines[1] == '{"b": 2}'

    # Test missing file
    missing = tmp_path / "missing.jsonl"
    assert _read_transcript_lines(missing) == []

    # Test capping at max bytes
    f2 = tmp_path / "large.jsonl"
    large_content = "x" * (_MAX_FILE_BYTES + 100)
    f2.write_text(large_content)

    lines = _read_transcript_lines(f2)
    assert sum(len(line) for line in lines) <= _MAX_FILE_BYTES

@patch("headroom.subscription.session_tracking.find_transcript_files")
def test_compute_window_tokens(mock_find, tmp_path: Path):
    f = tmp_path / "test.jsonl"

    # Create test lines
    lines = [
        # Valid entry inside window (sonnet)
        json.dumps({
            "timestamp": "2024-01-01T12:30:00Z",
            "message": {
                "model": "claude-3-sonnet-20240229",
                "usage": {"input_tokens": 100, "output_tokens": 50}
            }
        }),
        # Valid entry inside window (opus)
        json.dumps({
            "timestamp": "2024-01-01T12:45:00Z",
            "message": {
                "model": "claude-3-opus-20240229",
                "usage": {"input_tokens": 100}
            }
        }),
        # Entry outside window (before)
        json.dumps({
            "timestamp": "2024-01-01T11:00:00Z",
            "message": {
                "model": "claude-3-sonnet-20240229",
                "usage": {"input_tokens": 100}
            }
        }),
        # Entry outside window (after)
        json.dumps({
            "timestamp": "2024-01-01T14:00:00Z",
            "message": {
                "model": "claude-3-sonnet-20240229",
                "usage": {"input_tokens": 100}
            }
        }),
        # Invalid JSON
        "invalid json",
        # Missing timestamp
        json.dumps({"message": {"usage": {"input_tokens": 100}}}),
        # Missing usage
        json.dumps({"timestamp": "2024-01-01T12:30:00Z"}),
        # Unattributed model
        json.dumps({
            "timestamp": "2024-01-01T12:50:00Z",
            "message": {
                "usage": {"input_tokens": 100}
            }
        }),
    ]

    f.write_text("\n".join(lines))
    mock_find.return_value = [f]

    # 2024-01-01T12:00:00Z to 2024-01-01T13:00:00Z
    # Start: 1704110400, End: 1704114000
    start_ts = 1704110400.0
    end_ts = 1704114000.0

    result = compute_window_tokens(start_ts, end_ts)

    # 100 (sonnet) + 100 (opus) + 100 (unattributed)
    assert result.input == 300
    # 50 (sonnet)
    assert result.output == 50
    assert result.total_raw() == 350

    # Weights:
    # sonnet: 1.0 * (100 + 50) = 150
    # opus: 2.0 * 100 = 200
    # unattributed: 1.0 * 100 = 100
    # Total weighted: 450

    assert result.weighted_token_equivalent == 450.0

    assert "claude-3-sonnet-20240229" in result.by_model
    assert "claude-3-opus-20240229" in result.by_model

    sonnet_dict = result.by_model["claude-3-sonnet-20240229"]
    assert sonnet_dict["input"] == 100
    assert sonnet_dict["output"] == 50

    opus_dict = result.by_model["claude-3-opus-20240229"]
    assert opus_dict["input"] == 100
    assert opus_dict["output"] == 0
