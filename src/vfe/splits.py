from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TaskRecord:
    task_id: int
    suite: str
    task_name: str
    language_instruction: str
    demo_relative_path: str

    def to_json(self) -> dict:
        return asdict(self)


def grab_language_from_task_name(task_name: str) -> str:
    """Match LIBERO's filename-to-language conversion without importing LIBERO."""

    if task_name and task_name[0].isupper():
        if "SCENE10" in task_name:
            language = task_name[task_name.find("SCENE") + 8 :]
        else:
            language = task_name[task_name.find("SCENE") + 7 :]
    else:
        language = task_name
    return language.replace("_", " ").strip()


def _candidate_task_map_paths(libero_root: Path) -> Iterable[Path]:
    if libero_root.is_file():
        yield libero_root
    yield libero_root / "libero" / "libero" / "benchmark" / "libero_suite_task_map.py"
    yield libero_root / "libero" / "benchmark" / "libero_suite_task_map.py"
    yield libero_root / "benchmark" / "libero_suite_task_map.py"


def resolve_task_map_path(libero_root: str | Path) -> Path:
    root = Path(libero_root).expanduser().resolve()
    for candidate in _candidate_task_map_paths(root):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find libero_suite_task_map.py under {root}. "
        "Pass --libero-root pointing to third_party/LIBERO or to the task map file."
    )


def load_libero_task_map(task_map_path: str | Path) -> dict[str, list[str]]:
    """Read libero_task_map from source with ast.literal_eval."""

    path = Path(task_map_path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "libero_task_map":
                    return ast.literal_eval(node.value)
    raise ValueError(f"Could not find libero_task_map assignment in {path}")


def discover_libero100_tasks(
    libero_root: str | Path = "third_party/LIBERO",
    suite_order: tuple[str, str] = ("libero_90", "libero_10"),
) -> list[TaskRecord]:
    """Return the 100 LIBERO task records as libero_90 followed by libero_10."""

    task_map = load_libero_task_map(resolve_task_map_path(libero_root))
    records: list[TaskRecord] = []
    for suite in suite_order:
        if suite not in task_map:
            raise KeyError(f"{suite} not found in LIBERO task map")
        for task_name in task_map[suite]:
            records.append(
                TaskRecord(
                    task_id=len(records),
                    suite=suite,
                    task_name=task_name,
                    language_instruction=grab_language_from_task_name(task_name),
                    demo_relative_path=f"{suite}/{task_name}_demo.hdf5",
                )
            )
    if len(records) != 100:
        raise ValueError(f"Expected 100 LIBERO-100 tasks, found {len(records)}")
    return records


def numeric_demo_sort_key(demo_key: str) -> tuple[int, str]:
    if demo_key.startswith("demo_"):
        suffix = demo_key[5:]
        if suffix.isdigit():
            return int(suffix), demo_key
    return 10**9, demo_key


def split_train_test_demo_keys(
    demo_keys: list[str],
    train_count: int = 45,
    test_count: int = 5,
    strict_count: bool = True,
) -> tuple[list[str], list[str]]:
    ordered = sorted(demo_keys, key=numeric_demo_sort_key)
    expected = train_count + test_count
    if strict_count and len(ordered) != expected:
        raise ValueError(f"Expected exactly {expected} demos, found {len(ordered)}")
    if len(ordered) < expected:
        raise ValueError(f"Need at least {expected} demos, found {len(ordered)}")
    return ordered[:train_count], ordered[train_count : train_count + test_count]
