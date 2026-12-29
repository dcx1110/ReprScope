"""Check source-checkout commands and documentation entry points."""

import runpy
import sys
from pathlib import Path

import pytest

import reprscope
from reprscope import cli

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], "compare"),
        (["--help"], "demo"),
        (["--version"], reprscope.__version__),
        (["dit", "--help"], "--subfolder"),
        (["text", "--help"], "--max-length"),
    ],
)
def test_source_cli_help(args, expected, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["main.py", *args])
    with pytest.raises(SystemExit) as status:
        runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
    assert status.value.code == 0
    assert expected in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "command"),
    [
        (["--model", "resnet18", "--data-path", "examples"], "images"),
        (["demo", "--architecture", "vit"], "demo"),
    ],
)
def test_source_cli_dispatch(args, command, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", *args])
    calls = []
    monkeypatch.setattr(cli, "_run", calls.append)
    runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
    assert len(calls) == 1 and calls[0].command == command
