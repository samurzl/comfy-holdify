"""ComfyUI node implementation for masked RAFT keyframe hold selection."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    from .hold_logic import (
        build_hold_index_map,
        iter_fixed_windows,
        validate_score_mode,
        validate_sequence_metadata,
        validate_window_size,
    )
except ImportError:
    from hold_logic import (
        build_hold_index_map,
        iter_fixed_windows,
        validate_score_mode,
        validate_sequence_metadata,
        validate_window_size,
    )


_RAFT_CACHE: Dict[Tuple[str, str], Tuple[torch.nn.Module, object | None]] = {}


def _mps_is_available() -> bool:
    mps_backend = getattr(torch.backends, "mps", None)
    return bool(mps_backend and mps_backend.is_available())


def _resolve_device(device_name: str) -> str:
    if device_name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if _mps_is_available():
            return "mps"
        return "cpu"

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    if device_name == "mps" and not _mps_is_available():
        raise RuntimeError("MPS was requested, but it is not available on this system.")

    return device_name


def _get_raft_bundle(model_name: str, device_name: str) -> Tuple[torch.nn.Module, object | None]:
    cache_key = (model_name, device_name)
    if cache_key in _RAFT_CACHE:
        return _RAFT_CACHE[cache_key]

    try:
        from torchvision.models.optical_flow import raft_large, raft_small
    except ImportError as exc:
        raise RuntimeError(
            "torchvision with optical flow support is required. "
            "Install a torchvision build that matches your existing PyTorch install."
        ) from exc

    model_builders = {
        "small": raft_small,
        "large": raft_large,
    }
    try:
        builder = model_builders[model_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported RAFT model {model_name!r}.") from exc

    weights = None
    preprocess = None

    try:
        from torchvision.models.optical_flow import (
            Raft_Large_Weights,
            Raft_Small_Weights,
        )

        weight_enums = {
            "small": Raft_Small_Weights.DEFAULT,
            "large": Raft_Large_Weights.DEFAULT,
        }
        weights = weight_enums[model_name]
        preprocess = weights.transforms()
        model = builder(weights=weights, progress=False)
    except ImportError:
        model = builder(pretrained=True, progress=False)

    model = model.eval().to(device_name)
    _RAFT_CACHE[cache_key] = (model, preprocess)
    return model, preprocess


def _normalize_masks(
    masks: torch.Tensor,
    expected_batch: int,
    expected_height: int,
    expected_width: int,
) -> torch.Tensor:
    if masks.ndim == 2:
        masks = masks.unsqueeze(0)
    elif masks.ndim == 3:
        if tuple(int(dim) for dim in masks.shape) == (
            expected_batch,
            expected_height,
            expected_width,
        ):
            pass
        elif tuple(int(dim) for dim in masks.shape) == (expected_height, expected_width, 1):
            masks = masks.permute(2, 0, 1)
    elif masks.ndim == 4 and masks.shape[-1] == 1:
        masks = masks.squeeze(-1)

    if masks.ndim != 3:
        raise ValueError(
            "masks must have shape [H, W], [B, H, W], [H, W, 1], or [B, H, W, 1]."
        )

    validate_sequence_metadata(
        tuple(int(dim) for dim in (expected_batch, expected_height, expected_width, 3)),
        tuple(int(dim) for dim in masks.shape),
    )
    return masks.to(dtype=torch.float32)


def _pad_to_multiple_of_eight(batch: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
    _, _, height, width = batch.shape
    pad_height = (-height) % 8
    pad_width = (-width) % 8

    if pad_height == 0 and pad_width == 0:
        return batch, height, width

    padded = F.pad(batch, (0, pad_width, 0, pad_height), mode="replicate")
    return padded, height, width


def _prepare_raft_inputs(
    previous_images: torch.Tensor,
    candidate_images: torch.Tensor,
    previous_masks: torch.Tensor,
    candidate_masks: torch.Tensor,
    preprocess: object | None,
    device_name: str,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    previous_masked = previous_images * previous_masks.unsqueeze(-1)
    candidate_masked = candidate_images * candidate_masks.unsqueeze(-1)

    previous_batch = previous_masked.permute(0, 3, 1, 2).to(device=device_name, dtype=torch.float32)
    candidate_batch = candidate_masked.permute(0, 3, 1, 2).to(device=device_name, dtype=torch.float32)

    previous_batch, crop_height, crop_width = _pad_to_multiple_of_eight(previous_batch)
    candidate_batch, _, _ = _pad_to_multiple_of_eight(candidate_batch)

    if preprocess is None:
        previous_batch = previous_batch.mul(2.0).sub(1.0)
        candidate_batch = candidate_batch.mul(2.0).sub(1.0)
    else:
        previous_batch, candidate_batch = preprocess(previous_batch, candidate_batch)

    return previous_batch, candidate_batch, crop_height, crop_width


def _reduce_window_scores(
    flow_magnitude: torch.Tensor, union_masks: torch.Tensor, score_mode: str
) -> torch.Tensor:
    flattened_flow = flow_magnitude.reshape(flow_magnitude.shape[0], -1)
    flattened_masks = union_masks.reshape(union_masks.shape[0], -1)
    weighted_flow = flattened_flow * flattened_masks

    if score_mode == "mean":
        denominator = flattened_masks.sum(dim=1)
        numerator = weighted_flow.sum(dim=1)
        scores = torch.zeros_like(numerator)
        nonzero = denominator > 0
        scores[nonzero] = numerator[nonzero] / denominator[nonzero]
        return scores

    if score_mode == "sum":
        return weighted_flow.sum(dim=1)

    if score_mode == "max":
        return weighted_flow.max(dim=1).values

    raise ValueError(f"Unsupported score_mode {score_mode!r}.")


def _score_window_candidates(
    images: torch.Tensor,
    masks: torch.Tensor,
    previous_pick: int,
    candidate_indices: Sequence[int],
    score_mode: str,
    model_name: str,
    device_name: str,
) -> List[float]:
    if not candidate_indices:
        return []

    model, preprocess = _get_raft_bundle(model_name, device_name)

    candidate_index_tensor = torch.tensor(candidate_indices, device=images.device, dtype=torch.long)
    candidate_images = images.index_select(0, candidate_index_tensor)
    candidate_masks = masks.index_select(0, candidate_index_tensor)

    previous_images = images[previous_pick].unsqueeze(0).expand(len(candidate_indices), -1, -1, -1)
    previous_masks = masks[previous_pick].unsqueeze(0).expand(len(candidate_indices), -1, -1)

    union_masks = torch.maximum(previous_masks, candidate_masks).to(dtype=torch.float32)
    has_mask = union_masks.reshape(len(candidate_indices), -1).sum(dim=1) > 0
    scores = torch.zeros(len(candidate_indices), dtype=torch.float32)

    if not torch.any(has_mask):
        return scores.tolist()

    previous_batch = previous_images[has_mask]
    candidate_batch = candidate_images[has_mask]
    previous_mask_batch = previous_masks[has_mask]
    candidate_mask_batch = candidate_masks[has_mask]
    union_mask_batch = union_masks[has_mask].to(device=device_name, dtype=torch.float32)

    previous_batch, candidate_batch, crop_height, crop_width = _prepare_raft_inputs(
        previous_batch,
        candidate_batch,
        previous_mask_batch,
        candidate_mask_batch,
        preprocess,
        device_name,
    )

    with torch.inference_mode():
        flow_predictions = model(previous_batch, candidate_batch)
        flow = flow_predictions[-1][:, :, :crop_height, :crop_width]

    flow_magnitude = torch.linalg.vector_norm(flow, ord=2, dim=1)
    reduced_scores = _reduce_window_scores(flow_magnitude, union_mask_batch, score_mode).to(scores.device)
    scores[has_mask.cpu()] = reduced_scores.cpu()
    return scores.tolist()


class MaskedRAFTKeyframeHold:
    CATEGORY = "Holdify"
    FUNCTION = "hold_keyframes"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("held_images", "held_masks")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Dict[str, Tuple[object, ...]]]:
        return {
            "required": {
                "images": ("IMAGE",),
                "masks": ("MASK",),
                "window_size": ("INT", {"default": 4, "min": 1, "step": 1}),
                "score_mode": (("mean", "sum", "max"), {"default": "mean"}),
                "raft_model": (("small", "large"), {"default": "small"}),
                "device": (("auto", "cuda", "mps", "cpu"), {"default": "auto"}),
            }
        }

    def hold_keyframes(
        self,
        images: torch.Tensor,
        masks: torch.Tensor,
        window_size: int,
        score_mode: str,
        raft_model: str,
        device: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        validate_window_size(window_size)
        validate_score_mode(score_mode)

        num_frames, height, width = validate_sequence_metadata(images.shape, masks.shape)
        normalized_masks = _normalize_masks(masks, num_frames, height, width).to(device=images.device)
        runtime_device = _resolve_device(device)

        selected_keyframes = [0]

        for start, end in iter_fixed_windows(num_frames, window_size):
            candidate_indices = list(range(start, end))
            candidate_scores = _score_window_candidates(
                images=images,
                masks=normalized_masks,
                previous_pick=selected_keyframes[-1],
                candidate_indices=candidate_indices,
                score_mode=score_mode,
                model_name=raft_model,
                device_name=runtime_device,
            )

            best_candidate = candidate_indices[0]
            best_score = candidate_scores[0]
            for candidate_index, candidate_score in zip(candidate_indices[1:], candidate_scores[1:]):
                if candidate_score > best_score:
                    best_candidate = candidate_index
                    best_score = candidate_score

            selected_keyframes.append(best_candidate)

        hold_index_map = build_hold_index_map(num_frames, selected_keyframes)
        hold_index_tensor = torch.tensor(hold_index_map, device=images.device, dtype=torch.long)

        held_images = images.index_select(0, hold_index_tensor)
        held_masks = normalized_masks.index_select(0, hold_index_tensor)
        return held_images, held_masks


NODE_CLASS_MAPPINGS = {
    "MaskedRAFTKeyframeHold": MaskedRAFTKeyframeHold,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskedRAFTKeyframeHold": "Masked RAFT Keyframe Hold",
}
