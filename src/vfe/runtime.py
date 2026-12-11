"""Inference-only VFE adapter for online progress retrieval.

This module intentionally lives with VFE rather than in the vendored RICL
fork.  It reconstructs the exact data and model contract recorded in a VFE
checkpoint and exposes a small ``predict(observation, task_id)`` interface.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import VfeFrameDataset, derive_context_max_timesteps
from .data_splits import load_preset_preprocess_config, resolve_data_split, resolve_processed_dir
from .evaluate import load_model, validate_checkpoint_ground_truth_provenance
from .model import CONTEXT_BACKBONES, GEMMA3_NATIVE_STYLE_270M_CONTEXT_BACKBONE, HF_IMAGE_BACKBONES
from .vfe_presets import load_vfe_preset


class LiberoVfeProgressPredictor:
    """Run a trained LIBERO VFE and return normalized progress in ``[0, 1]``."""

    _IMAGE_KEYS = {
        "agentview_rgb": "top",
        "eye_in_hand_rgb": "wrist",
    }

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        repo_root: str | Path,
        device: str | None = None,
        context_demo_index: int = 0,
        data_split_config: str | Path | None = None,
        vfe_config: str | Path | None = None,
        use_context_feature_cache: bool = False,
    ) -> None:
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = load_model(Path(checkpoint).expanduser().resolve(), self.device)
        run_config = dict(getattr(self.model, "checkpoint_run_config", {}))
        if not run_config:
            raise ValueError("VFE checkpoint does not record run_config")

        data_split_preset = str(run_config["data_split_preset"])
        data_split_config = self._resolve_path(data_split_config or run_config["data_split_config"])
        resolved_preset = run_config.get("resolved_vfe_preset")
        if resolved_preset is None or vfe_config is not None:
            vfe_config = self._resolve_path(vfe_config or run_config.get("vfe_config", "configs/vfe_presets.json"))
            resolved_preset = load_vfe_preset(str(run_config["vfe_preset"]), vfe_config)
        model_preset = dict(resolved_preset["model"])
        # Checkpoints may embed presets written before sampling mode was explicit.
        model_preset.setdefault("context_sampling_mode", "end_anchored")
        if "context_max_timesteps" not in model_preset:
            model_preset["context_max_timesteps"] = derive_context_max_timesteps(
                int(model_preset["context_max_original_timesteps"]),
                int(model_preset["context_stride"]),
            )
        feature_preset = dict(resolved_preset["context_features"])

        preprocess_config = load_preset_preprocess_config(data_split_preset, data_split_config)
        ground_truth_version = str(preprocess_config["ground_truth_version"])
        processed_base = self._resolve_path(preprocess_config["output_dir"])
        processed_dir = resolve_processed_dir(processed_base, ground_truth_version)
        validate_checkpoint_ground_truth_provenance(
            checkpoint_legacy_ground_truth_version=getattr(
                self.model, "checkpoint_legacy_ground_truth_version", None
            ),
            checkpoint_data_split_preset=getattr(self.model, "checkpoint_data_split_preset", None),
            requested_data_split_preset=data_split_preset,
            config_ground_truth_version=ground_truth_version,
        )
        if ground_truth_version != "per_demo_relative_progress_v1":
            raise ValueError(
                "Online progress retrieval requires a VFE trained with per_demo_relative_progress_v1; "
                f"checkpoint uses {ground_truth_version!r}"
            )

        task_ids: set[int] = set()
        query_demo_ids_by_task: dict[int, list[str]] = {}
        context_demo_ids_by_task: dict[int, list[str]] = {}
        for phase in ("train", "eval_unseen"):
            try:
                split = resolve_data_split(
                    preset_name=data_split_preset,
                    phase=phase,
                    preset_path=data_split_config,
                )
            except KeyError:
                continue
            task_ids.update(int(task_id) for task_id in split["task_id_set"])
            query_demo_ids_by_task.update(
                {int(key): list(value) for key, value in split.get("query_demo_ids_by_task", {}).items()}
            )
            context_demo_ids_by_task.update(
                {int(key): list(value) for key, value in split.get("context_demo_ids_by_task", {}).items()}
            )
        if not task_ids:
            raise ValueError(f"VFE data preset {data_split_preset!r} has no train or eval_unseen tasks")

        self.context_enabled = self.model.config.backbone in CONTEXT_BACKBONES
        context_max_timesteps = int(model_preset["context_max_timesteps"])
        if self.model.config.context_sampling_mode != model_preset["context_sampling_mode"]:
            raise ValueError("VFE checkpoint and preset context sampling modes differ")
        if self.context_enabled and context_max_timesteps != self.model.config.context_max_timesteps:
            raise ValueError("VFE checkpoint and recorded context sampling have different sequence lengths")
        proprio_key = str(model_preset["proprio_key"])
        if self.model.config.proprio_dim == 0:
            proprio_key = ""
        context_native_feature_dir = None
        if (
            use_context_feature_cache
            and bool(feature_preset["enabled"])
            and self.context_enabled
            and self.model.config.backbone == GEMMA3_NATIVE_STYLE_270M_CONTEXT_BACKBONE
            and self.model.config.freeze_vision
        ):
            context_native_feature_dir = self._resolve_path(feature_preset["output_dir"])

        self.dataset = VfeFrameDataset(
            processed_dir,
            data_split_preset=data_split_preset,
            split="all",
            obs_key=str(model_preset["obs_key"]),
            proprio_key=proprio_key,
            image_size=int(model_preset["image_size"]),
            query_history_offsets=self.model.config.query_history_offsets,
            task_id_filter=task_ids,
            query_demo_ids_by_task=query_demo_ids_by_task,
            context_demo_ids_by_task=context_demo_ids_by_task,
            context_enabled=self.context_enabled,
            context_progress_enabled=bool(self.model.config.context_progress_enabled),
            context_selection="eval_fixed",
            context_obs_key=str(model_preset["context_obs_key"]),
            context_image_size=int(model_preset["context_image_size"]),
            context_max_timesteps=context_max_timesteps,
            context_sampling_mode=model_preset["context_sampling_mode"],
            context_stride=int(model_preset["context_stride"]),
            context_max_original_timesteps=int(model_preset["context_max_original_timesteps"]),
            context_native_feature_dir=context_native_feature_dir,
            native_vision_model_name=str(self.model.config.native_vision_model_name),
            native_vision_model_revision=self.model.config.native_vision_model_revision,
            context_feature_model_name=feature_preset.get("model_name"),
            context_feature_model_revision=feature_preset.get("model_revision"),
            context_feature_tokens_per_image=int(feature_preset.get("tokens_per_image", 256)),
            context_native_feature_stage=feature_preset["stage"],
            context_native_feature_dtype=feature_preset["feature_dtype"],
        )
        if self.dataset.infer_proprio_dim() != self.model.config.proprio_dim:
            raise ValueError("VFE runtime proprio dimension does not match its checkpoint")
        self.obs_keys = list(self.dataset.obs_keys)
        unsupported = sorted(set(self.obs_keys).difference(self._IMAGE_KEYS))
        if unsupported:
            raise ValueError(f"RICL LIBERO cannot supply these VFE observation keys: {unsupported}")
        self.context_demo_ids_by_task = context_demo_ids_by_task
        if context_demo_index < 0:
            raise ValueError("context_demo_index must be non-negative")
        self.context_demo_index = int(context_demo_index)
        for task_id, demo_ids in context_demo_ids_by_task.items():
            if self.context_enabled and self.context_demo_index >= len(demo_ids):
                raise ValueError(f"Task {task_id} has no context demo at index {self.context_demo_index}")
        self._context_tokens: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._lock = threading.Lock()

    def _resolve_path(self, path: str | Path) -> Path:
        resolved = Path(path).expanduser()
        return resolved.resolve() if resolved.is_absolute() else (self.repo_root / resolved).resolve()

    def _image_tensor(self, image: np.ndarray) -> torch.Tensor:
        # RICL uses upright LIBERO images, while the VFE training HDF5 stores the
        # inverse orientation. Restore the training orientation before applying
        # the VFE image pipeline.
        raw_orientation = np.ascontiguousarray(np.asarray(image)[::-1, ::-1])
        return self.dataset._image_to_tensor(raw_orientation, image_size=self.dataset.image_size)

    def _query_images(self, observation: dict[str, Any]) -> torch.Tensor:
        histories: list[np.ndarray] | None = None
        if "vfe_query_top_history" in observation:
            top = np.asarray(observation["vfe_query_top_history"])
            wrist = np.asarray(observation["vfe_query_wrist_history"])
            if len(top) != len(self.model.config.query_history_offsets) or len(wrist) != len(top):
                raise ValueError("VFE query history does not match checkpoint query_history_offsets")
            histories = [top, wrist]

        per_history: list[torch.Tensor] = []
        history_count = len(self.model.config.query_history_offsets)
        for history_index in range(history_count):
            views: list[torch.Tensor] = []
            for obs_key in self.obs_keys:
                source = self._IMAGE_KEYS[obs_key]
                if histories is None:
                    if history_count != 1:
                        raise KeyError("A history VFE requires vfe_query_*_history in each RICL request")
                    image = observation.get(f"vfe_query_{source}_image", observation[f"query_{source}_image"])
                else:
                    image = histories[0 if source == "top" else 1][history_index]
                views.append(self._image_tensor(image))
            per_history.append(views[0] if len(views) == 1 else torch.stack(views, dim=0))
        query = per_history[0] if history_count == 1 else torch.stack(per_history, dim=0)
        return query.unsqueeze(0)

    def _query_proprio(self, observation: dict[str, Any]) -> torch.Tensor:
        if self.model.config.proprio_dim == 0:
            return torch.empty((1, 0), dtype=torch.float32, device=self.device)
        if len(self.model.config.query_history_offsets) == 1:
            values = np.asarray(observation["vfe_query_proprio"], dtype=np.float32)
        else:
            values = np.asarray(observation["vfe_query_proprio_history"], dtype=np.float32)
        expected = (self.model.config.proprio_dim,)
        if len(self.model.config.query_history_offsets) > 1:
            expected = (len(self.model.config.query_history_offsets), self.model.config.proprio_dim)
        if values.shape != expected:
            raise ValueError(f"VFE query proprio has shape {values.shape}; expected {expected}")
        return torch.from_numpy(values).unsqueeze(0).to(self.device)

    def _encode_context(self, task_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._context_tokens.get(task_id)
        if cached is not None:
            return cached
        context_demo_id = self.context_demo_ids_by_task[task_id][self.context_demo_index]
        context = self.dataset.load_context_demo(task_id, context_demo_id)
        context_images = context.get("context_images")
        native_features = context.get("context_native_features")
        native_positions = None
        if native_features is not None:
            slot_indices = context["context_feature_slot_indices"]
            num_slots, num_views = native_features.shape[:2]
            native_features = native_features.reshape(num_slots * num_views, *native_features.shape[2:])
            native_features = native_features.to(self.device)
            native_positions = torch.stack(
                (
                    torch.zeros(num_slots * num_views, dtype=torch.long),
                    slot_indices.repeat_interleave(num_views),
                    torch.arange(num_views, dtype=torch.long).repeat(num_slots),
                ),
                dim=1,
            )
            native_positions = native_positions.to(self.device)
        tokens, mask = self.model.encode_context_tokens_for_eval(
            context_images.unsqueeze(0) if context_images is not None else None,
            context["context_proprio"].unsqueeze(0).to(self.device),
            context["context_valid_mask"].unsqueeze(0).to(self.device),
            context.get("context_progress").unsqueeze(0).to(self.device)
            if context.get("context_progress") is not None
            else None,
            native_features,
            native_positions,
        )
        cached = (tokens.contiguous(), mask.contiguous())
        self._context_tokens[task_id] = cached
        return cached

    @torch.no_grad()
    def predict(self, observation: dict[str, Any], task_id: int) -> float:
        task_id = int(task_id)
        if task_id not in self.dataset.tasks:
            raise KeyError(f"Task {task_id} is absent from the VFE data split")
        with self._lock:
            query_image = self._query_images(observation)
            if self.model.config.backbone not in HF_IMAGE_BACKBONES:
                query_image = query_image.to(self.device)
            query_proprio = self._query_proprio(observation)
            language = [str(self.dataset.task_entry(task_id)["language_instruction"])]
            if self.context_enabled:
                context_tokens, context_mask = self._encode_context(task_id)
                logits = self.model(
                    query_image=query_image,
                    language=language,
                    query_proprio=query_proprio,
                    precomputed_context_tokens=context_tokens,
                    precomputed_context_mask=context_mask,
                )
            else:
                logits = self.model(
                    query_image=query_image,
                    language=language,
                    query_proprio=query_proprio,
                )
            value = float(self.model.expected_value(logits).item())
        value_min = float(self.model.config.value_min)
        value_max = float(self.model.config.value_max)
        return float(np.clip((value - value_min) / (value_max - value_min), 0.0, 1.0))

    def close(self) -> None:
        self.dataset.close()
