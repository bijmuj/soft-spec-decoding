from dataclasses import dataclass
from typing import Literal

from gister.config import changed_fields, option, parse_config, run_name


@dataclass(frozen=True)
class ExampleConfig:
    """An example."""

    width: int = option(512, "model width")
    mode: Literal["det", "flow"] = option("det", "mode")
    direct: bool = option(False, "flag")
    caches: str = option("", "comma list")


def test_parse_reads_every_type():
    config = parse_config(ExampleConfig, ["--width", "768", "--mode", "flow", "--direct", "--caches", "a,b"])
    assert config == ExampleConfig(768, "flow", True, "a,b")
    assert parse_config(ExampleConfig, []) == ExampleConfig()


def test_run_name_lists_only_changed_fields():
    assert run_name("stage2", ExampleConfig()) == "stage2"
    config = ExampleConfig(width=768, direct=True, caches="cache_pb,cache_pb2")
    assert changed_fields(config) == {"width": 768, "direct": True, "caches": "cache_pb,cache_pb2"}
    assert run_name("stage2", config) == "stage2_width-768_direct_caches-cache_pb+cache_pb2"


def test_long_run_names_end_in_a_hash():
    name = run_name("stage2", ExampleConfig(caches="x" * 300))
    assert len(name) <= 120
    assert name != run_name("stage2", ExampleConfig(caches="x" * 299 + "y"))


def test_explicit_name_wins():
    @dataclass(frozen=True)
    class Named:
        name: str = option("", "run name")
        width: int = option(512, "model width")

    assert run_name("stage2", Named(name="baseline", width=768)) == "baseline"
    assert run_name("stage2", Named(width=768)) == "stage2_width-768"
