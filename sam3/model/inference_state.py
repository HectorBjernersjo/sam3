# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set, Union, TYPE_CHECKING
from collections import OrderedDict
import torch
import numpy as np

if TYPE_CHECKING:
    from sam3.model.data_misc import BatchedDatapoint
    from sam3.model.geometry_encoders import Prompt

@dataclass
class ImageInferenceState:
    original_height: int = 0
    original_width: int = 0
    original_heights: list[int] = field(default_factory=list)
    original_widths: list[int] = field(default_factory=list)
    backbone_out: dict[str, Any] = field(default_factory=dict)
    geometric_prompt: Prompt | None = None
    boxes: torch.Tensor | None = None
    masks: torch.Tensor | None = None
    masks_logits: torch.Tensor | None = None
    scores: torch.Tensor | None = None

@dataclass
class TrackerInferenceState:
    offload_video_to_cpu: bool = False
    offload_state_to_cpu: bool = False
    device: torch.device | None = None
    storage_device: torch.device | None = None
    images: list[torch.Tensor] | torch.Tensor | None = None
    num_frames: int = 0
    video_height: int = 0
    video_width: int = 0
    point_inputs_per_obj: dict[int, dict[int, dict[str, torch.Tensor]]] = field(default_factory=dict)
    mask_inputs_per_obj: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    cached_features: dict[int, tuple[torch.Tensor, dict[str, Any]]] = field(default_factory=dict)
    constants: dict[str, Any] = field(default_factory=dict)
    obj_id_to_idx: OrderedDict[int, int] = field(default_factory=OrderedDict)
    obj_idx_to_id: OrderedDict[int, int] = field(default_factory=OrderedDict)
    obj_ids: list[int] = field(default_factory=list)
    output_dict: dict[str, dict[int, dict[str, Any]]] = field(default_factory=lambda: {
        "cond_frame_outputs": {},
        "non_cond_frame_outputs": {},
    })
    first_ann_frame_idx: int | None = None
    output_dict_per_obj: dict[int, dict[str, dict[int, Any]]] = field(default_factory=dict)
    temp_output_dict_per_obj: dict[int, dict[str, dict[int, Any]]] = field(default_factory=dict)
    consolidated_frame_inds: dict[str, set[int]] = field(default_factory=lambda: {
        "cond_frame_outputs": set(),
        "non_cond_frame_outputs": set(),
    })
    tracking_has_started: bool = False
    frames_already_tracked: dict[int, dict[str, Any]] = field(default_factory=dict)
    # Extra fields for sam3_video_inference
    backbone_out: dict[str, Any] | None = None

@dataclass
class VideoInferenceState:
    image_size: int = 0
    num_frames: int = 0
    orig_height: int = 0
    orig_width: int = 0
    constants: dict[str, Any] = field(default_factory=dict)
    input_batch: BatchedDatapoint | None = None
    tracker_inference_states: list[TrackerInferenceState] = field(default_factory=list)
    tracker_metadata: dict[str, Any] = field(default_factory=dict)
    feature_cache: dict[int | str, Any] = field(default_factory=dict)
    cached_frame_outputs: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    action_history: list[dict[str, Any]] = field(default_factory=list)
    is_image_only: bool = False
    previous_stages_out: list[str | None] = field(default_factory=list)
    text_prompt: str | None = None
    per_frame_raw_point_input: list[tuple[torch.Tensor, torch.Tensor] | None] = field(default_factory=list)
    per_frame_raw_box_input: list[tuple[torch.Tensor, torch.Tensor] | None] = field(default_factory=list)
    per_frame_visual_prompt: list[Prompt | None] = field(default_factory=list)
    per_frame_geometric_prompt: list[Prompt | None] = field(default_factory=list)
    per_frame_cur_step: list[int] = field(default_factory=list)
    visual_prompt_embed: torch.Tensor | None = None
    visual_prompt_mask: torch.Tensor | None = None

@dataclass
class Session:
    state: VideoInferenceState
    session_id: str
    start_time: float
