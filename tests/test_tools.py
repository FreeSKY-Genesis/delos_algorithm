"""Tests for the non-Python assets: schema, completions, man page and SVG."""
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import fields

import jsonschema
import pytest
import yaml

from delos.train.cli import build_parser
from delos.train.config import TrainConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as handle:
        return handle.read()


def _cli_options():
    parser = build_parser()
    return {
        option
        for action in parser._actions
        for option in action.option_strings
        if option.startswith("--")
    }


def test_schema_matches_config_dataclass():
    schema = json.loads(_read("configs/train.schema.json"))
    assert set(schema["properties"]) == {field.name for field in fields(TrainConfig)}
    assert schema["additionalProperties"] is False


def test_repository_config_validates_against_schema():
    schema = json.loads(_read("configs/train.schema.json"))
    config = yaml.safe_load(_read("configs/train.yaml"))
    jsonschema.validate(instance=config, schema=schema)


def test_schema_rejects_invalid_config():
    schema = json.loads(_read("configs/train.schema.json"))
    config = yaml.safe_load(_read("configs/train.yaml"))
    for key, value in (("batch_size", 1), ("feature_dim", 4096), ("epochs", 0)):
        broken = dict(config)
        broken[key] = value
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(instance=broken, schema=schema)
    broken = dict(config)
    broken["unexpected"] = 1
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=broken, schema=schema)


def test_completions_cover_every_cli_option():
    options = _cli_options()
    for path in ("completions/delos-train.bash",
                 "completions/_delos-train",
                 "completions/delos-train.fish"):
        text = _read(path)
        if path.endswith(".fish"):
            # fish completions use "-l name", not "--name"
            missing = sorted(option for option in options
                             if option.lstrip("-") not in text)
        else:
            missing = sorted(option for option in options if option not in text)
        assert not missing, "{} lacks {}".format(path, missing)


def test_shell_syntax_and_bash_completion():
    for path in ("completions/delos-train.bash", "scripts/check.sh"):
        subprocess.run(["bash", "-n", os.path.join(ROOT, path)], check=True)
    script = r'''
source completions/delos-train.bash
COMP_WORDS=(delos-train --dev)
COMP_CWORD=1
_delos_train
printf "%s\n" "DOLLAR{COMPREPLY[@]}"
'''.replace("DOLLAR", chr(36))
    result = subprocess.run(
        ["bash", "-c", script], cwd=ROOT, check=True,
        capture_output=True, text=True,
    )
    assert "--device" in result.stdout.split()


def test_zsh_syntax_if_available():
    if shutil.which("zsh") is None:
        pytest.skip("zsh is not installed")
    subprocess.run(["zsh", "-n", os.path.join(ROOT, "completions/_delos-train")],
                   check=True)


def test_fish_syntax_if_available():
    if shutil.which("fish") is None:
        pytest.skip("fish is not installed")
    subprocess.run(
        ["fish", "--no-execute", os.path.join(ROOT, "completions/delos-train.fish")],
        check=True,
    )


def test_man_page_covers_cli_options():
    text = _read("man/delos-train.1").replace("\\-", "-")
    for option in _cli_options():
        assert option in text, option


def test_man_page_renders_if_available():
    path = os.path.join(ROOT, "man/delos-train.1")
    if shutil.which("groff"):
        subprocess.run(["groff", "-man", "-z", path], check=True)
    elif shutil.which("mandoc"):
        result = subprocess.run(["mandoc", "-T", "utf8", path],
                                check=True, capture_output=True, text=True)
        assert "DELOS-TRAIN" in result.stdout
    else:
        pytest.skip("neither groff nor mandoc is installed")


def test_network_figure_assets():
    png = os.path.join(ROOT, "assets/network_overview.png")
    svg = os.path.join(ROOT, "assets/network_overview.svg")
    assert os.path.exists(png) and os.path.exists(svg)
    with open(png, "rb") as handle:
        assert handle.read(8) == bytes.fromhex("89504e470d0a1a0a")
    svg_text = _read("assets/network_overview.svg")
    assert "DELOS network" in svg_text
    tree = ET.parse(svg)
    root = tree.getroot()
    assert root.tag.endswith("svg")


def test_check_script_is_executable():
    path = os.path.join(ROOT, "scripts/check.sh")
    assert os.access(path, os.X_OK)
    assert os.path.exists(os.path.join(ROOT, ".gitattributes"))
