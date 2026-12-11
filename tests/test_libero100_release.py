"""CPU checks for the published LIBERO split, data relocation, and online adapter."""
import copy
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading

import h5py
import numpy as np
import pytest
import torch

from vfe.data_splits import load_preset_preprocess_config, resolve_data_split
from vfe.libero_preprocess import preprocess_libero100
from vfe.model import VfeModelConfig
from vfe.progress_rpc import ProgressRpcServer, recv_message, send_message
from vfe.splits import TaskRecord

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("libero100_runner", ROOT / "libero100/run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
download_spec = importlib.util.spec_from_file_location("libero100_download", ROOT / "libero100/download.py")
download = importlib.util.module_from_spec(download_spec)
download_spec.loader.exec_module(download)


def test_checkpoint_download_uses_pinned_hashes_and_rejects_unsafe_paths(tmp_path):
    checkpoint = tmp_path / "params.bin"
    checkpoint.write_bytes(b"weights")
    artifact = {"files": {"params.bin": {"size_bytes": 7, "sha256": download.sha256(checkpoint)}}}
    download.verify(tmp_path, artifact)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        download.verify(tmp_path, artifact)
    for relative in ["../outside", "/outside", "."]:
        with pytest.raises(ValueError, match="Unsafe"):
            download.safe_path(tmp_path, relative)


def test_split_and_corpus_guard_against_task_and_demo_leakage(tmp_path):
    split = runner.read_json(ROOT / "libero100/task_split.json")
    runner.validate_split(split)
    tasks = []
    for group, prefix in [("train_tasks", "train"), ("unseen_eval_tasks", "eval")]:
        for task in split[group]:
            tasks.append({
                **task, "is_train": prefix == "train",
                "query_demo_ids": task[f"{prefix}_query_demo_ids"],
                "context_demo_ids": task[f"{prefix}_context_demo_ids"],
            })
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps({"tasks": tasks}))
    runner.validate_corpus(tmp_path, split)
    tasks[0]["is_train"] = False
    path.write_text(json.dumps({"tasks": tasks}))
    with pytest.raises(ValueError, match="split mismatch"):
        runner.validate_corpus(tmp_path, split)
    broken = copy.deepcopy(split)
    broken["train_tasks"][0]["train_context_demo_ids"][0] = broken["train_tasks"][0]["train_query_demo_ids"][0]
    with pytest.raises(ValueError, match="partition"):
        runner.validate_split(broken)


def test_plans_do_not_create_work_directories(tmp_path):
    work = tmp_path / "path with spaces"
    for action in ["setup", "evaluate"]:
        result = subprocess.run(
            [sys.executable, str(ROOT / "libero100/run.py"), action, "--work-dir", str(work)],
            cwd=tmp_path, capture_output=True, text=True, check=True,
        )
        assert str(work) in result.stdout
        assert not work.exists()
    result = subprocess.run(
        [sys.executable, str(ROOT / "libero100/run.py"), "evaluate", "--gpu-ids", "0,0"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "distinct" in result.stderr


def test_libero_preprocess_and_runtime_use_relocated_raw_context(tmp_path, monkeypatch):
    from vfe import evaluate, libero_preprocess, runtime

    full = runner.read_json(ROOT / "libero100/task_split.json")
    tasks = [full["train_tasks"][0], full["unseen_eval_tasks"][0]]
    records = [TaskRecord(t["task_id"], t["suite"], t["task_name"], t["language_instruction"], "") for t in tasks]
    monkeypatch.setattr(libero_preprocess, "discover_libero100_tasks", lambda **kwargs: records)
    for task in tasks:
        folder = tmp_path / "datasets" / task["suite"]
        folder.mkdir(parents=True, exist_ok=True)
        with h5py.File(folder / f"{task['task_name']}_demo.hdf5", "w") as f:
            for i in range(50):
                demo = f.create_group(f"data/demo_{i}")
                demo.create_dataset("actions", data=np.zeros((2, 7), np.float32))
                obs = demo.create_group("obs")
                for camera in ["agentview_rgb", "eye_in_hand_rgb"]:
                    obs.create_dataset(camera, data=np.zeros((2, 8, 8, 3), np.uint8))
                obs.create_dataset("joint_states", data=np.zeros((2, 7), np.float32))
                obs.create_dataset("gripper_states", data=np.zeros((2, 2), np.float32))
    data = runner.read_json(ROOT / "libero100/vfe_data_splits.json")
    data[runner.PRESET]["manifest"] = str(ROOT / "libero100/task_split.json")
    data[runner.PRESET]["preprocess"].update(
        dataset_root=str(tmp_path / "datasets"), output_dir=str(tmp_path / "processed"),
    )
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps(data))
    options = load_preset_preprocess_config(runner.PRESET, config)
    options.pop("dataset_format")
    preprocess_libero100(data_split_preset=runner.PRESET, **options)
    labels = np.load(tmp_path / f"processed/value_targets/per_demo_relative_progress_v1/labels/task_{records[0].task_id:03d}/demo_0.npz")
    np.testing.assert_array_equal(labels["value_continuous"], [-1, 0])
    assert len(resolve_data_split(preset_name=runner.PRESET, phase="eval_unseen", preset_path=config)["task_id_set"]) == 30

    class Model(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.bias = torch.nn.Parameter(torch.zeros(1))
            self.encodes = 0

        def encode_context_tokens_for_eval(self, images, proprio, valid_mask, progress, features, positions):
            assert images is not None and features is None
            assert images.shape[1] == 104
            self.encodes += 1
            return torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool)

        def forward(self, **kwargs):
            return torch.zeros(1, 201) + self.bias

        def expected_value(self, logits):
            return torch.tensor(-0.25)

    # Exercise the real checkpoint loader with only the exported inference
    # fields. The full model/backbones are replaced by a tiny CPU module.
    checkpoint = tmp_path / "inference.pt"
    torch.save({
        "model_state": {"bias": torch.zeros(1)},
        "model_config": {
            "backbone": "gemma3_native_style_270m_context", "proprio_dim": 9,
            "context_max_timesteps": 104, "context_views": 2, "freeze_vision": True,
        },
        "run_config": {
            "data_split_preset": runner.PRESET,
            "data_split_config": "libero100/local/vfe_data_splits.json",
            "vfe_config": "libero100/vfe_presets.json",
            "vfe_preset": "gemma3_270m_native_dualres_context104_stride5_freeze_vision_independent_context_attention",
        },
    }, checkpoint)
    assert set(torch.load(checkpoint, weights_only=True)) == {"model_state", "model_config", "run_config"}
    monkeypatch.setattr(evaluate, "ValueFunctionEstimator", Model)
    predictor = runtime.LiberoVfeProgressPredictor(
        checkpoint, repo_root=tmp_path, device="cpu", data_split_config=config,
        vfe_config=ROOT / "libero100/vfe_presets.json",
    )
    observation = {
        "query_top_image": np.zeros((8, 8, 3), np.uint8),
        "query_wrist_image": np.zeros((8, 8, 3), np.uint8),
        "vfe_query_proprio": np.zeros(9, np.float32),
    }
    try:
        assert predictor.predict(observation, records[1].task_id) == 0.75
        assert predictor.predict(observation, records[1].task_id) == 0.75
        assert predictor.model.encodes == 1
    finally:
        predictor.close()


def test_progress_rpc_round_trip_and_error_reporting():
    class Predictor:
        def predict(self, observation, task_id):
            if task_id != 7:
                raise KeyError(task_id)
            return observation["progress"]

    server = ProgressRpcServer(("127.0.0.1", 0), Predictor())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for payload in [{"type": "health"}, {"observation": {"progress": 0.6}, "task_id": 7}, {"observation": {}, "task_id": 8}]:
            with socket.create_connection(server.server_address, timeout=2) as sock:
                send_message(sock, payload)
                response = recv_message(sock)
            if payload.get("type") == "health":
                assert response == {"ok": True}
            elif payload["task_id"] == 7:
                assert response == {"ok": True, "progress": 0.6}
            else:
                assert not response["ok"] and "KeyError" in response["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
