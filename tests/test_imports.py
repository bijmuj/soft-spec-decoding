import subprocess
import sys

CORE_MODULES = (
    "gister.target",
    "gister.paths",
    "gister.config",
    "gister.data",
    "gister.head",
    "gister.metrics",
    "gister.nn",
    "gister.selection",
    "gister.stage1_eval",
    "gister.models.stage1",
    "gister.models.stage2",
    "gister.models.span",
    "gister.checkpoints",
)
HEAVY_LIBRARIES = ("transformers", "datasets")


def test_core_modules_load_without_heavy_libraries():
    code = "\n".join(
        [
            "import sys",
            *[f"import {module}" for module in CORE_MODULES],
            f"print(','.join(name for name in {HEAVY_LIBRARIES!r} if name in sys.modules))",
        ]
    )
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert loaded == "", f"core modules pulled in {loaded}"
