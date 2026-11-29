"""Run configs as dataclasses.

Each entry point defines one frozen dataclass. Its fields are the command-line flags (help text comes from the
field's `help` metadata), the whole config is saved in every checkpoint and results file, and the run name lists
only the fields that differ from the defaults, so two runs with the same name have the same config.
"""

import argparse
import dataclasses
import hashlib
import json
import subprocess
import typing
from pathlib import Path
from typing import Any, Literal

MAX_NAME_LEN = 120


def option(default: Any, help: str) -> Any:  # noqa: A002 - mirrors argparse's own keyword
    """A dataclass field with help text for the command line."""
    return dataclasses.field(default=default, metadata={"help": help})


def parse_config[ConfigT](config_class: type[ConfigT], argv: list[str] | None = None) -> ConfigT:
    """Build an argparse parser from the dataclass fields and return a filled-in config."""
    hints = typing.get_type_hints(config_class)
    parser = argparse.ArgumentParser(
        description=config_class.__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    for field in dataclasses.fields(config_class):
        hint = hints[field.name]
        flag = "--" + field.name
        help_text = field.metadata.get("help", "").replace("%", "%%")  # argparse formats help with %
        if hint is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default, help=help_text)
        elif typing.get_origin(hint) is Literal:
            choices = typing.get_args(hint)
            parser.add_argument(flag, choices=choices, default=field.default, type=type(choices[0]), help=help_text)
        else:
            parser.add_argument(flag, type=hint, default=field.default, help=help_text)
    return config_class(**vars(parser.parse_args(argv)))


def changed_fields(config: Any) -> dict[str, Any]:
    """Fields whose value differs from the dataclass default, in declaration order."""
    defaults = type(config)()
    return {
        field.name: getattr(config, field.name)
        for field in dataclasses.fields(config)
        if getattr(config, field.name) != getattr(defaults, field.name)
    }


def run_name(prefix: str, config: Any, skip: tuple[str, ...] = ()) -> str:
    """The config's `name` field if set, else prefix + the non-default fields, e.g. stage2_direct_steps-10000_seed-1.
    Long names end in a short hash."""
    if getattr(config, "name", ""):
        return config.name
    skip = (*skip, "name")
    parts = [prefix]
    for name, value in changed_fields(config).items():
        if name in skip:
            continue
        if isinstance(value, bool):
            parts.append(name if value else f"no-{name}")
        else:
            parts.append(f"{name}-{str(value).replace(',', '+').replace('/', '-')}")
    name = "_".join(parts)
    if len(name) > MAX_NAME_LEN:
        digest = hashlib.sha1(json.dumps(dataclasses.asdict(config), sort_keys=True).encode()).hexdigest()[:8]
        name = name[: MAX_NAME_LEN - 9] + "_" + digest
    return name


def git_state() -> dict[str, Any]:
    """The commit the code ran from and whether the tree had uncommitted changes, saved with every result."""
    repo = Path(__file__).resolve().parent.parent

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "gister", "scripts"))}
