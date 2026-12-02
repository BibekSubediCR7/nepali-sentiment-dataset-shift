"""Settings from configs/*.yaml. Paths are relative to the repo root."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve(value):
    if isinstance(value, dict):
        return {k: _resolve(v) for k, v in value.items()}
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def paths() -> dict:
    return _resolve(load_yaml("paths"))


def experiment() -> dict:
    return load_yaml("experiment")


def set_experiment_value(key: str, value) -> None:
    """Update one value in experiment.yaml without losing the comments."""
    import re
    path = CONFIG_DIR / "experiment.yaml"
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(rf"^({re.escape(key)}:\s*)([^#\n]*?)(\s*(#.*)?)$", re.M)
    if not pattern.search(text):
        raise KeyError(f"{key} not found in experiment.yaml")
    text = pattern.sub(lambda m: f"{m.group(1)}{value}{m.group(3)}", text, count=1)
    path.write_text(text, encoding="utf-8")
