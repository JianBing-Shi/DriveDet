from __future__ import annotations

from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "bdd100k"


def resolve_data_yaml(data: str | Path | None = None) -> Path:
    candidate = Path(data).expanduser() if data else DEFAULT_DATA_ROOT
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    candidate = candidate.resolve()

    if candidate.is_file():
        return candidate

    for name in ("data.yaml", "bdd100k.yaml", "dataset.yaml"):
        yaml_path = candidate / name
        if yaml_path.is_file():
            return yaml_path

    raise FileNotFoundError(
        f"No dataset YAML found under {candidate}. Expected data.yaml, "
        "bdd100k.yaml, or dataset.yaml."
    )


def load_data_yaml(data: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required: pip install PyYAML") from error
    yaml_path = resolve_data_yaml(data)
    with yaml_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if "train" not in config or "val" not in config:
        raise ValueError(f"Dataset YAML must define train and val: {yaml_path}")
    return yaml_path, config


def class_names(config: dict[str, Any]) -> list[str]:
    names = config.get("names")
    if isinstance(names, dict):
        return [str(names[index]) for index in sorted(names, key=lambda value: int(value))]
    if isinstance(names, list):
        return [str(name) for name in names]
    raise ValueError("Dataset YAML must contain a list or integer-keyed mapping named 'names'.")
