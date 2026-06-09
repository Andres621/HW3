"""Input/output helpers for HW3 target packages."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_ready(data), f, indent=2)
        f.write("\n")


def load_target(target_dir_or_json: str | Path) -> dict[str, Any]:
    path = Path(target_dir_or_json)
    if path.is_dir():
        path = path / "target_orbit.json"
    return load_json(path)


def load_ephemeris(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    t = np.asarray(data["t"], dtype=float)
    y = np.vstack([data[name] for name in ("x", "y", "z", "vx", "vy", "vz")])
    return t, y


def load_arrival_conditions(path: str | Path) -> list[dict[str, Any]]:
    data = load_json(path)
    if isinstance(data, dict):
        return data.get("candidates", [])
    return data


def save_arrival_conditions(path: str | Path, candidates: list[dict[str, Any]], metadata: dict[str, Any] | None = None) -> None:
    payload = {"metadata": metadata or {}, "candidates": candidates}
    save_json(path, payload)


def save_states_csv(path: str | Path, t: np.ndarray, y: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y, dtype=float)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "x", "y", "z", "vx", "vy", "vz"])
        for k, tk in enumerate(np.asarray(t, dtype=float)):
            writer.writerow([tk, *y[:, k]])


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_ready(v) for v in value]
    if isinstance(value, tuple):
        return [_json_ready(v) for v in value]
    return value
