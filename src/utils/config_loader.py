from pathlib import Path
from typing import Any, Dict
import yaml


def load_yaml(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file and return it as a dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)