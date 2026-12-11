from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .splits import numeric_demo_sort_key


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_dataset_path(dataset_root: str | Path, suite: str, task_name: str) -> Path:
    root = Path(dataset_root).expanduser()
    expected = root / suite / f"{task_name}_demo.hdf5"
    if expected.exists():
        return expected.resolve()

    flat = root / f"{task_name}_demo.hdf5"
    if flat.exists():
        return flat.resolve()

    matches = sorted(root.rglob(f"{task_name}_demo.hdf5"))
    if matches:
        return matches[0].resolve()
    raise FileNotFoundError(f"Could not find {suite}/{task_name}_demo.hdf5 under {root}")


def list_demo_keys(h5_file: h5py.File) -> list[str]:
    if "data" not in h5_file:
        raise KeyError("HDF5 file does not contain a top-level 'data' group")
    return sorted([key for key in h5_file["data"].keys() if key.startswith("demo_")], key=numeric_demo_sort_key)


def get_demo_length(h5_file: h5py.File, demo_key: str) -> int:
    group = h5_file[f"data/{demo_key}"]
    if "num_samples" in group.attrs:
        return int(group.attrs["num_samples"])
    if "actions" in group:
        return int(group["actions"].shape[0])
    if "obs" in group:
        for obs_key in group["obs"]:
            return int(group[f"obs/{obs_key}"].shape[0])
    raise KeyError(f"Could not infer length for {demo_key}")


def get_language_instruction(h5_file: h5py.File, fallback: str) -> str:
    try:
        problem_info = json.loads(h5_file["data"].attrs["problem_info"])
        language = problem_info.get("language_instruction", fallback)
        if isinstance(language, list):
            language = "".join(str(part) for part in language)
        return str(language).strip().strip('"')
    except Exception:
        return fallback


def available_obs_keys(h5_file: h5py.File, demo_key: str) -> list[str]:
    group_path = f"data/{demo_key}/obs"
    if group_path not in h5_file:
        return []
    return sorted(list(h5_file[group_path].keys()))


def save_demo_labels(
    path: str | Path,
    *,
    value_continuous: np.ndarray,
    value_bin: np.ndarray,
    demo_length: int,
    demo_id: str,
    task_id: int,
    task_name: str,
    demo_role: str,
    task_split: str,
    demo_split: str,
    source_hdf5: str,
    num_bins: int,
    value_min: float,
    value_max: float,
    data_split_preset: str,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        value_continuous=np.asarray(value_continuous, dtype=np.float32),
        value_bin=np.asarray(value_bin, dtype=np.int64),
        demo_length=np.asarray(demo_length, dtype=np.int64),
        demo_id=np.asarray(demo_id),
        task_id=np.asarray(task_id, dtype=np.int64),
        task_name=np.asarray(task_name),
        demo_role=np.asarray(demo_role),
        task_split=np.asarray(task_split),
        demo_split=np.asarray(demo_split),
        source_hdf5=np.asarray(source_hdf5),
        num_bins=np.asarray(num_bins, dtype=np.int64),
        value_min=np.asarray(value_min, dtype=np.float32),
        value_max=np.asarray(value_max, dtype=np.float32),
        data_split_preset=np.asarray(data_split_preset),
    )
