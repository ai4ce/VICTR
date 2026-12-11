"""Historical LIBERO HDF5 preprocessing used by Table III."""
from __future__ import annotations
import json
from pathlib import Path
import h5py
import numpy as np
from .data_splits import versioned_processed_dir
from .labels import PER_DEMO_GROUND_TRUTH_VERSION, discretize_values, ground_truth_values, validate_ground_truth_version
from .libero_io import available_obs_keys, get_demo_length, get_language_instruction, list_demo_keys, resolve_dataset_path, save_demo_labels, write_json
from .splits import discover_libero100_tasks, split_train_test_demo_keys

def preprocess_libero100(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    libero_root: str | Path = "third_party/LIBERO",
    seed: int = 0,
    demos_per_task: int = 50,
    train_demos_per_task: int = 45,
    test_demos_per_task: int = 5,
    num_bins: int = 201,
    value_min: float = -1.0,
    value_max: float = 0.0,
    strict_demo_count: bool = True,
    paper_reference_path: str = "ref",
    data_split_preset: str,
    ground_truth_version: str,
) -> dict:
    ground_truth_version = validate_ground_truth_version(ground_truth_version)
    base_output_dir = Path(output_dir).expanduser().resolve()
    output_dir = versioned_processed_dir(base_output_dir, ground_truth_version).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    task_records = discover_libero100_tasks(libero_root=libero_root)
    if train_demos_per_task <= 0 or test_demos_per_task <= 0:
        raise ValueError("train_demos_per_task and test_demos_per_task must be positive")
    if train_demos_per_task + test_demos_per_task != demos_per_task:
        raise ValueError("train_demos_per_task + test_demos_per_task must equal demos_per_task")

    tasks_dir = output_dir / "tasks"
    labels_dir = output_dir / "labels"
    manifest_rows: list[dict] = []
    task_summaries: list[dict] = []

    length_min = None
    length_max = None
    value_seen_min = float("inf")
    value_seen_max = float("-inf")
    bin_seen_min = int(10**9)
    bin_seen_max = int(-10**9)
    demos_processed = 0
    example_label_path = None
    example_task_path = None

    for task in task_records:
        task_split = "all"
        dataset_path = resolve_dataset_path(dataset_root, task.suite, task.task_name)

        with h5py.File(dataset_path, "r") as h5_file:
            demo_keys = list_demo_keys(h5_file)
            if strict_demo_count and len(demo_keys) != demos_per_task:
                raise ValueError(f"Expected exactly {demos_per_task} demos, found {len(demo_keys)} in {dataset_path}")
            if len(demo_keys) < demos_per_task:
                raise ValueError(f"Need at least {demos_per_task} demos, found {len(demo_keys)} in {dataset_path}")
            demo_keys = demo_keys[:demos_per_task]
            lengths = {demo_key: get_demo_length(h5_file, demo_key) for demo_key in demo_keys}
            task_max_length = max(lengths.values())
            language = get_language_instruction(h5_file, task.language_instruction)
            obs_keys = available_obs_keys(h5_file, demo_keys[0]) if demo_keys else []

        train_demo_ids, test_demo_ids = split_train_test_demo_keys(
            demo_keys,
            train_count=train_demos_per_task,
            test_count=test_demos_per_task,
            strict_count=True,
        )
        demo_split_by_id = {demo_id: "train" for demo_id in train_demo_ids}
        demo_split_by_id.update({demo_id: "test" for demo_id in test_demo_ids})

        demo_entries: list[dict] = []
        for demo_key in demo_keys:
            demo_role = "value"
            demo_split = demo_split_by_id[demo_key]
            demo_length = lengths[demo_key]
            values = ground_truth_values(
                ground_truth_version=ground_truth_version,
                demo_length=demo_length,
                task_max_length=task_max_length,
                value_min=value_min,
                value_max=value_max,
            )
            bins = discretize_values(values, num_bins=num_bins, value_min=value_min, value_max=value_max)

            if (
                ground_truth_version == PER_DEMO_GROUND_TRUTH_VERSION
                and demo_length > 1
                and values[0] != value_min
            ):
                raise AssertionError(f"First value for task {task.task_id} {demo_key} is not {value_min}")
            if values[-1] != 0.0:
                raise AssertionError(f"Last value for task {task.task_id} {demo_key} is not 0")
            if values.min() < value_min or values.max() > value_max:
                raise AssertionError(f"Continuous labels out of range for task {task.task_id} {demo_key}")
            if bins.min() < 0 or bins.max() >= num_bins:
                raise AssertionError(f"Bin labels out of range for task {task.task_id} {demo_key}")

            label_path = labels_dir / f"task_{task.task_id:03d}" / f"{demo_key}.npz"
            save_demo_labels(
                label_path,
                value_continuous=values,
                value_bin=bins,
                demo_length=demo_length,
                demo_id=demo_key,
                task_id=task.task_id,
                task_name=task.task_name,
                demo_role=demo_role,
                task_split=task_split,
                demo_split=demo_split,
                source_hdf5=str(dataset_path),
                num_bins=num_bins,
                value_min=value_min,
                value_max=value_max,
                data_split_preset=data_split_preset,
            )
            rel_label_path = str(label_path.relative_to(output_dir))
            demo_entries.append(
                {
                    "demo_id": demo_key,
                    "demo_role": demo_role,
                    "demo_split": demo_split,
                    "demo_length": demo_length,
                    "label_path": rel_label_path,
                    "source_hdf5": str(dataset_path),
                }
            )
            manifest_rows.append(
                {
                    "task_id": task.task_id,
                    "task_name": task.task_name,
                    "suite": task.suite,
                    "task_split": task_split,
                    "demo_id": demo_key,
                    "demo_role": demo_role,
                    "demo_split": demo_split,
                    "demo_length": demo_length,
                    "label_path": rel_label_path,
                    "source_hdf5": str(dataset_path),
                }
            )

            demos_processed += 1
            length_min = demo_length if length_min is None else min(length_min, demo_length)
            length_max = demo_length if length_max is None else max(length_max, demo_length)
            value_seen_min = min(value_seen_min, float(values.min()))
            value_seen_max = max(value_seen_max, float(values.max()))
            bin_seen_min = min(bin_seen_min, int(bins.min()))
            bin_seen_max = max(bin_seen_max, int(bins.max()))
            if example_label_path is None:
                example_label_path = str(label_path)

        task_payload = {
            "task_id": task.task_id,
            "task_name": task.task_name,
            "suite": task.suite,
            "language_instruction": language,
            "task_split": task_split,
            "demo_ids": demo_keys,
            "train_demo_ids": train_demo_ids,
            "test_demo_ids": test_demo_ids,
            "task_max_demo_length": task_max_length,
            "value_range": [value_min, value_max],
            "data_split_preset": data_split_preset,
            "num_bins": num_bins,
            "dataset_path": str(dataset_path),
            "obs_keys": obs_keys,
            "demos": demo_entries,
        }
        task_path = tasks_dir / f"task_{task.task_id:03d}.json"
        write_json(task_path, task_payload)
        if example_task_path is None:
            example_task_path = str(task_path)
        task_summaries.append(
            {
                "task_id": task.task_id,
                "task_name": task.task_name,
                "suite": task.suite,
                "task_split": task_split,
                "train_demo_ids": train_demo_ids,
                "test_demo_ids": test_demo_ids,
                "language_instruction": language,
                "metadata_path": str(task_path.relative_to(output_dir)),
                "dataset_path": str(dataset_path),
            }
        )

    manifest_path = output_dir / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in manifest_rows),
        encoding="utf-8",
    )

    summary = {
        "dataset": "LIBERO-100",
        "num_total_tasks": len(task_records),
        "num_train_tasks": len(task_records),
        "num_test_tasks": len(task_records),
        "train_task_ids": [task.task_id for task in task_records],
        "test_task_ids": [task.task_id for task in task_records],
        "num_demos_processed": demos_processed,
        "demos_per_task": demos_per_task,
        "train_demos_per_task": train_demos_per_task,
        "test_demos_per_task": test_demos_per_task,
        "value_range": [value_min, value_max],
        "base_output_dir": str(base_output_dir),
        "num_bins": num_bins,
        "task_split_mode": "all_tasks_for_train_and_test",
        "task_split_seed": seed,
        "demo_split_mode": "deterministic_first_45_train_last_5_test",
        "paper_reference_path": paper_reference_path,
        "data_split_preset": data_split_preset,
        "dataset_root": str(Path(dataset_root).expanduser()),
        "output_dir": str(output_dir),
        "tasks": task_summaries,
        "length_min": length_min,
        "length_max": length_max,
        "value_min_seen": value_seen_min,
        "value_max_seen": value_seen_max,
        "bin_min_seen": bin_seen_min,
        "bin_max_seen": bin_seen_max,
        "example_task_metadata_path": example_task_path,
        "example_demo_label_path": example_label_path,
        "manifest_path": str(manifest_path),
    }
    write_json(output_dir / "summary.json", summary)

    print("Preprocessing complete")
    print(f"tasks processed: {summary['num_total_tasks']}")
    print("task split: all 100 tasks are available in both train and test splits")
    print(f"train/test demos per task: {train_demos_per_task}/{test_demos_per_task}")
    print(f"demos processed: {summary['num_demos_processed']}")
    print(f"demo length min/max: {length_min}/{length_max}")
    print(f"continuous value min/max: {value_seen_min:.6f}/{value_seen_max:.6f}")
    print(f"bin label min/max: {bin_seen_min}/{bin_seen_max}")
    print(f"example task metadata: {example_task_path}")
    print(f"example demo labels: {example_label_path}")
    print(f"summary: {output_dir / 'summary.json'}")
    return summary
