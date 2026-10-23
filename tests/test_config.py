"""Tests for :mod:`rfstream.config`: loading, precedence and safe naming."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from rfstream.config import (
    CONFIG_ENV,
    ConfigError,
    RuntimeConfig,
    slugify,
    timestamp_slug,
    unique_path,
)

MOMENT = datetime(2026, 10, 23, 15, 4, 0, tzinfo=timezone.utc)


def test_the_defaults_point_at_observations(tmp_path: Path) -> None:
    config = RuntimeConfig.load(environ={})
    assert config.data_root == Path("observations")
    assert config.catalog_path == config.data_root
    assert (config.log_level, config.log_format) == ("INFO", "text")


def test_a_toml_file_sets_every_section(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        "\n".join(
            [
                "[paths]",
                f'data_root = "{tmp_path / "data"}"',
                f'catalog_root = "{tmp_path / "cat"}"',
                f'log_dir = "{tmp_path / "log"}"',
                "[logging]",
                'level = "debug"',
                'format = "json"',
                "[naming]",
                'template = "{name}.{timestamp}"',
            ]
        ),
        encoding="utf-8",
    )
    config = RuntimeConfig.load(path, environ={})

    assert config.data_root == tmp_path / "data"
    assert config.catalog_path == tmp_path / "cat"
    assert config.log_dir == tmp_path / "log"
    assert (config.log_level, config.log_format) == ("DEBUG", "json")
    assert config.source == path


def test_a_json_file_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"paths": {"data_root": "/tmp/rf"}}), encoding="utf-8")
    assert RuntimeConfig.load(path, environ={}).data_root == Path("/tmp/rf")


def test_the_environment_wins_over_the_file(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[paths]\ndata_root = "/from/file"\n', encoding="utf-8")
    config = RuntimeConfig.load(path, environ={"RFSTREAM_DATA_ROOT": "/from/env"})
    assert config.data_root == Path("/from/env")


def test_the_config_variable_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "custom.toml"
    path.write_text('[logging]\nlevel = "warning"\n', encoding="utf-8")
    config = RuntimeConfig.load(None, environ={CONFIG_ENV: str(path)})
    assert config.log_level == "WARNING"


def test_a_missing_config_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="missing file"):
        RuntimeConfig.load(None, environ={CONFIG_ENV: str(tmp_path / "nope.toml")})


def test_an_unknown_section_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[nonsense]\nvalue = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown config section"):
        RuntimeConfig.load(path, environ={})


def test_an_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[paths]\ndata_rot = "/tmp"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown key 'data_rot'"):
        RuntimeConfig.load(path, environ={})


def test_an_unknown_log_level_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown log level"):
        RuntimeConfig(log_level="LOUD")


def test_an_unknown_log_format_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown log format"):
        RuntimeConfig(log_format="xml")


def test_a_template_with_an_unknown_field_is_rejected() -> None:
    with pytest.raises(ConfigError, match="allowed fields"):
        RuntimeConfig(name_template="{name}_{station}")


def test_the_timestamp_is_utc_and_sortable() -> None:
    assert timestamp_slug(MOMENT) == "20261023T150400Z"


def test_a_naive_timestamp_is_taken_as_utc() -> None:
    assert timestamp_slug(datetime(2026, 10, 23, 15, 4, 0)) == "20261023T150400Z"


def test_slugify_keeps_safe_characters_and_collapses_the_rest() -> None:
    assert slugify("HI scan/01 #2") == "HI_scan_01_2"
    assert slugify("...") == "observation"


def test_the_destination_carries_the_name_and_the_timestamp(tmp_path: Path) -> None:
    config = RuntimeConfig(data_root=tmp_path)
    destination = config.destination("hi scan", suffix=".cu8", moment=MOMENT)
    assert destination == tmp_path / "hi_scan_20261023T150400Z.cu8"


def test_the_destination_never_overwrites(tmp_path: Path) -> None:
    config = RuntimeConfig(data_root=tmp_path)
    first = config.destination("scan", moment=MOMENT)
    first.touch()
    second = config.destination("scan", moment=MOMENT)
    assert second.name == f"{first.stem}-1"
    assert not second.exists()


def test_unique_can_be_switched_off_for_callers_that_validate_themselves(
    tmp_path: Path,
) -> None:
    config = RuntimeConfig(data_root=tmp_path)
    first = config.destination("scan", moment=MOMENT)
    first.touch()
    assert config.destination("scan", moment=MOMENT, unique=False) == first


def test_unique_path_skips_many_taken_names(tmp_path: Path) -> None:
    base = tmp_path / "x.cu8"
    for path in (base, tmp_path / "x-1.cu8", tmp_path / "x-2.cu8"):
        path.touch()
    assert unique_path(base) == tmp_path / "x-3.cu8"


def test_a_bad_suffix_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="suffix must start with a dot"):
        RuntimeConfig(data_root=tmp_path).destination("scan", suffix="h5")


def test_ensure_directories_creates_what_is_configured(tmp_path: Path) -> None:
    config = RuntimeConfig(
        data_root=tmp_path / "data",
        catalog_root=tmp_path / "cat",
        log_dir=tmp_path / "log",
    )
    config.ensure_directories()
    assert (tmp_path / "data").is_dir()
    assert (tmp_path / "cat").is_dir()
    assert (tmp_path / "log").is_dir()


def test_replace_returns_a_copy_and_rejects_typos(tmp_path: Path) -> None:
    config = RuntimeConfig(data_root=tmp_path)
    assert config.replace(log_level="debug").log_level == "DEBUG"
    assert config.data_root == tmp_path
    with pytest.raises(ConfigError, match="unknown configuration field"):
        config.replace(data_rot=tmp_path)


def test_describe_is_json_friendly(tmp_path: Path) -> None:
    view = RuntimeConfig(data_root=tmp_path).describe()
    assert view["data_root"] == str(tmp_path)
    assert view["catalog_path"] == str(tmp_path)
    json.dumps(view)
