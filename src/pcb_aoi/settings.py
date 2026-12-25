"""Command-line defaults from a YAML file (see configs/default.yaml)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def load_section(path: str | Path, section: str) -> dict:
    """One section of a settings file, e.g. "train". A missing section is empty."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read settings file {path}: {exc}") from exc
    values = data.get(section) or {} if isinstance(data, dict) else None
    if not isinstance(values, dict):
        raise ValueError(f"{path}: '{section}' must be a mapping of settings")
    return values


def parse_with_config(parser: argparse.ArgumentParser, section: str, argv=None) -> argparse.Namespace:
    """Parse arguments with an extra ``--config FILE`` option.

    The file's ``section`` supplies defaults and flags on the command line win.
    A key that isn't an option of this command is an error, so a typo in the
    file can't be silently ignored.
    """
    parser.add_argument("--config", help=f"YAML settings file; its '{section}' section sets defaults")
    # No abbreviations here: "--conf 0.5" would be taken for "--config 0.5".
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--config")
    path = pre.parse_known_args(argv)[0].config
    if path:
        try:
            values = load_section(path, section)
        except ValueError as exc:
            parser.error(str(exc))
        actions = {a.dest: a for a in parser._actions if a.dest not in ("help", "config")}
        unknown = sorted(set(values) - set(actions))
        if unknown:
            parser.error(f"{path}: unknown setting in '{section}': {', '.join(unknown)} "
                         f"(known: {', '.join(sorted(actions))})")
        for key, value in values.items():
            action = actions[key]
            if action.type and not isinstance(value, (list, type(None))):
                try:
                    values[key] = action.type(str(value))
                except (ValueError, argparse.ArgumentTypeError) as exc:
                    parser.error(f"{path}: {section}.{key}: {exc}")
            action.required = False
        parser.set_defaults(**values)
    return parser.parse_args(argv)
