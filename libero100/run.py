#!/usr/bin/env python3
"""Portable Table III evaluation. Commands print their plan unless --execute is set."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "libero100"
PRESET = "libero100_seed123_70_30_query40_ctx10_new"


def read_json(path):
    return json.loads(Path(path).read_text())


def validate_split(split):
    groups = [("train_tasks", "train"), ("unseen_eval_tasks", "eval")]
    seen = set()
    for key, prefix in groups:
        records = split[key]
        if len(records) != (70 if prefix == "train" else 30):
            raise ValueError(f"Wrong task count in {key}")
        for task in records:
            task_id = task["task_id"]
            if task_id in seen:
                raise ValueError(f"Overlapping or duplicate task {task_id}")
            seen.add(task_id)
            query = task[f"{prefix}_query_demo_ids"]
            context = task[f"{prefix}_context_demo_ids"]
            expected = {f"demo_{i}" for i in range(50)}
            if (len(query) != 40 or len(context) != 10 or set(query) & set(context)
                    or set(query) | set(context) != expected):
                raise ValueError(f"Invalid query/context partition for task {task_id}")
    if seen != set(range(100)):
        raise ValueError("Task IDs must cover 0..99")


def command(argv, *, cwd=ROOT, execute=False):
    argv = list(map(str, argv))
    print(f"(cd {shlex.quote(str(cwd))} && {shlex.join(argv)})", flush=True)
    if execute:
        subprocess.run(argv, cwd=cwd, check=True)


def verify_repositories(work, manifest):
    for name, spec in manifest["repositories"].items():
        path = work / "repos" / name
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True, capture_output=True, check=True,
        )
        if result.stdout.strip() != spec["revision"]:
            raise ValueError(f"{name} must be at {spec['revision']}")
        dirty = subprocess.run(
            ["git", "-C", str(path), "diff", "HEAD", "--quiet"], check=False,
        )
        if dirty.returncode:
            raise ValueError(f"{name} has tracked changes; use a clean pinned checkout")


def setup(args, manifest):
    for name, spec in manifest["repositories"].items():
        path = args.work_dir / "repos" / name
        if not path.exists():
            if args.execute:
                path.parent.mkdir(parents=True, exist_ok=True)
            argv = ["git", "clone"]
            if "branch" in spec:
                argv += ["--branch", spec["branch"]]
            command(argv + [spec["url"], path], execute=args.execute)
            command(["git", "-C", path, "checkout", "--detach", spec["revision"]], execute=args.execute)
        else:
            print(f"Keeping existing checkout: {path}")
    if args.execute:
        verify_repositories(args.work_dir, manifest)


def prepare(args):
    """Create machine-local references; never change checkpoint metadata."""
    if args.dataset_root is None:
        raise ValueError("prepare-vfe requires --dataset-root containing LIBERO-100 HDF5 demos")
    config = read_json(HERE / "vfe_data_splits.json")
    preset = config[PRESET]
    preset["manifest"] = str(HERE / "task_split.json")
    preset["preprocess"].update(
        dataset_root=str(args.dataset_root),
        libero_root=str(args.work_dir / "repos" / "LIBERO"),
        output_dir=str(args.work_dir / "processed" / "vfe"),
    )
    path = args.work_dir / "vfe_data_splits.json"
    print(f"Runtime data config: {path}")
    if args.execute:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2) + "\n")
    command([
        args.vfe_python, HERE / "prepare_vfe.py", "--data-split-config", path,
    ], execute=args.execute)


def build_corpora(args, manifest):
    work = args.work_dir
    runtime = work / "vfe_data_splits.json"
    if args.execute:
        verify_repositories(work, manifest)
        dataset_root = read_json(runtime)[PRESET]["preprocess"]["dataset_root"]
    else:
        dataset_root = args.dataset_root or "<dataset-root recorded by prepare-vfe>"
    ricl = work / "repos" / "ricl_openpi"
    openpi = work / "repos" / "openpi"
    source = work / "processed" / "ricl_libero100_70_30"
    command([
        args.ricl_python, ricl / "preprocessing/build_libero_ricl_corpus.py",
        "--dataset-root", dataset_root, "--libero-root", work / "repos/LIBERO",
        "--split-manifest", HERE / "task_split.json", "--output-dir", source,
        "--num-retrieved", "4", "--action-horizon", "10", "--embedding-type", "CLS",
        "--retrieval-backend", "dino", "--retrieval-seed", "0",
    ], cwd=ricl, execute=args.execute)
    for metric, suffix in [("vision", "dino_v2"), ("vision_progress", "dino_progress")]:
        command([
            args.openpi_python, openpi / "scripts/build_libero_victr_corpus.py",
            "--dino-corpus-dir", source,
            "--output-dir", work / "processed" / f"victr_libero100_70_30_{suffix}",
            "--query-embeddings-dir", work / "processed/query_embeddings",
            "--retrieval-metric", metric,
        ], cwd=openpi, execute=args.execute)


def validate_corpus(path, split):
    """Prevent evaluation on another 70/30 or demo split with the same task count."""
    metadata = read_json(path / "metadata.json")
    tasks = metadata["tasks"]
    if len(tasks) != 100 or len({t["task_id"] for t in tasks}) != 100:
        raise ValueError(f"Corpus must contain each of the 100 tasks exactly once: {path}")
    lookup = {t["task_id"]: t for t in tasks}
    for group, prefix in [("train_tasks", "train"), ("unseen_eval_tasks", "eval")]:
        for expected in split[group]:
            task = lookup[expected["task_id"]]
            if (task["suite"] != expected["suite"] or task["task_name"] != expected["task_name"]
                    or task["is_train"] is not (prefix == "train")
                    or set(task["query_demo_ids"]) != set(expected[f"{prefix}_query_demo_ids"])
                    or set(task["context_demo_ids"]) != set(expected[f"{prefix}_context_demo_ids"])):
                raise ValueError(f"Corpus split mismatch for task {expected['task_id']}")


def evaluate(args, manifest):
    spec = manifest["methods"][args.method]
    work = args.work_dir
    checkpoint = args.checkpoint or work / "checkpoints" / spec["checkpoint"]
    corpus = work / "processed" / spec["corpus"]
    output = args.output_dir or work / "outputs" / args.method
    gpus = args.gpu_ids.split(",")
    if not all(g.isdigit() for g in gpus) or len(gpus) != len(set(gpus)):
        raise ValueError("--gpu-ids must list distinct numeric GPU IDs")
    if args.clients < len(gpus) or args.clients % len(gpus):
        raise ValueError("--clients must be a positive multiple of the GPU count")
    if not 1 <= args.trials_per_task <= 50:
        raise ValueError("--trials-per-task must be in 1..50")
    env = {
        "WORK_DIR": str(work), "CONFIG_NAME": spec["config"],
        "CHECKPOINT_DIR": str(checkpoint), "CORPUS_DIR": str(corpus),
        "VFE_CHECKPOINT": str(args.vfe_checkpoint or work / "checkpoints/vfe/checkpoint_step_30000.pt"),
        "VFE_PYTHON": str(args.vfe_python), "OPENPI_PYTHON": str(args.openpi_python),
        "LIBERO_PYTHON": str(args.libero_python), "OUTPUT_DIR": str(output),
        "GPU_IDS": args.gpu_ids, "NUM_GPUS": str(len(gpus)), "NUM_CLIENTS": str(args.clients),
        "NUM_TRIALS_PER_TASK": str(args.trials_per_task), "SAVE_VIDEOS": "0",
        "VFE_CONTEXT_DEMO_INDEX": "0", "VFE_HISTORY_OFFSETS": "0",
    }
    print("env " + shlex.join([f"{k}={v}" for k, v in env.items()]) + " bash libero100/evaluate.sh")
    if args.execute:
        verify_repositories(work, manifest)
        validate_corpus(corpus, read_json(HERE / "task_split.json"))
        for required in manifest["artifacts"][args.method]["required"]:
            if not (checkpoint / required).exists():
                raise FileNotFoundError(f"Missing checkpoint component: {checkpoint / required}")
        if args.method == "victr":
            if not Path(env["VFE_CHECKPOINT"]).is_file():
                raise FileNotFoundError(env["VFE_CHECKPOINT"])
            if not (work / "vfe_data_splits.json").is_file():
                raise FileNotFoundError("Run prepare-vfe first")
        if output.exists():
            raise FileExistsError(f"Use a new --output-dir to preserve previous results: {output}")
        subprocess.run(["bash", str(HERE / "evaluate.sh")], cwd=ROOT, env={**os.environ, **env}, check=True)
        metrics = read_json(output / "metrics.json")
        total = metrics["overall"]
        tasks = [task for suite in metrics["suites"].values() for task in suite["tasks"]]
        if (metrics["status"] != "completed" or total["tasks"] != 30
                or total["episodes"] != 30 * args.trials_per_task or len(tasks) != 30
                or any(t["episodes"] != args.trials_per_task or len(t["episode_results"]) != args.trials_per_task
                       or any(e.get("error") for e in t["episode_results"]) for t in tasks)):
            raise ValueError("Evaluation is incomplete or contains rollout errors; inspect metrics.json")
        print(json.dumps(total, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "setup", "prepare-vfe", "build-corpora", "evaluate"])
    parser.add_argument("--execute", action="store_true", help="Execute the printed plan")
    parser.add_argument("--work-dir", type=Path, default=HERE / "local")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--method", choices=["baseline", "ricl", "victr"], default="victr")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--vfe-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--vfe-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--openpi-python", type=Path)
    parser.add_argument("--ricl-python", type=Path)
    parser.add_argument("--libero-python", type=Path)
    parser.add_argument("--gpu-ids", default="0,1")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--trials-per-task", type=int, default=50)
    args = parser.parse_args()
    for name in ["work_dir", "dataset_root", "checkpoint", "vfe_checkpoint", "output_dir", "vfe_python"]:
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    for name, default in [
        ("openpi_python", args.work_dir / "repos/openpi/.venv/bin/python"),
        ("ricl_python", args.work_dir / "repos/ricl_openpi/.venv/bin/python"),
        ("libero_python", args.work_dir / "venvs/libero/bin/python"),
    ]:
        setattr(args, name, (getattr(args, name) or default).expanduser().resolve())
    manifest = read_json(HERE / "manifest.json")
    validate_split(read_json(HERE / "task_split.json"))
    if args.action == "check":
        print("Split OK: 70 training tasks, 30 unseen tasks, disjoint 40-query/10-context demos.")
        for name, artifact in manifest["artifacts"].items():
            print(f"{name}: {artifact['status']}; expected at {args.work_dir / 'checkpoints' / artifact['path']}")
    elif args.action == "setup":
        setup(args, manifest)
    elif args.action == "prepare-vfe":
        prepare(args)
    elif args.action == "build-corpora":
        build_corpora(args, manifest)
    else:
        evaluate(args, manifest)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
