"""Pure-Python helpers for masked keyframe hold selection."""

from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Sequence, Tuple

VALID_SCORE_MODES = ("mean", "sum", "max")


def validate_window_size(window_size: int) -> int:
    if window_size < 1:
        raise ValueError("window_size must be at least 1.")
    return window_size


def validate_score_mode(score_mode: str) -> str:
    if score_mode not in VALID_SCORE_MODES:
        raise ValueError(
            f"score_mode must be one of {VALID_SCORE_MODES}, got {score_mode!r}."
        )
    return score_mode


def validate_image_batch_shape(image_shape: Sequence[int]) -> Tuple[int, int, int]:
    if len(image_shape) != 4:
        raise ValueError("images must have shape [B, H, W, C].")

    batch, height, width, channels = image_shape
    if batch < 1:
        raise ValueError("images batch is empty.")
    if height < 1 or width < 1:
        raise ValueError("images must have positive spatial dimensions.")
    if channels != 3:
        raise ValueError("images must have exactly 3 channels.")

    return int(batch), int(height), int(width)


def normalize_mask_shape(
    mask_shape: Sequence[int],
    expected_batch: Optional[int] = None,
    expected_height: Optional[int] = None,
    expected_width: Optional[int] = None,
) -> Tuple[int, int, int]:
    if len(mask_shape) == 2:
        height, width = mask_shape
        return 1, int(height), int(width)

    if len(mask_shape) == 3:
        dim0, dim1, dim2 = mask_shape
        if (
            expected_batch is not None
            and expected_height is not None
            and expected_width is not None
            and (dim0, dim1, dim2) == (expected_batch, expected_height, expected_width)
        ):
            return int(dim0), int(dim1), int(dim2)
        if dim2 == 1:
            return 1, int(dim0), int(dim1)
        return int(dim0), int(dim1), int(dim2)

    if len(mask_shape) == 4 and mask_shape[3] == 1:
        batch, height, width, _ = mask_shape
        return int(batch), int(height), int(width)

    raise ValueError(
        "masks must have shape [H, W], [B, H, W], [H, W, 1], or [B, H, W, 1]."
    )


def validate_sequence_metadata(
    image_shape: Sequence[int], mask_shape: Sequence[int]
) -> Tuple[int, int, int]:
    batch, height, width = validate_image_batch_shape(image_shape)
    mask_batch, mask_height, mask_width = normalize_mask_shape(
        mask_shape,
        expected_batch=batch,
        expected_height=height,
        expected_width=width,
    )

    if mask_batch < 1:
        raise ValueError("masks batch is empty.")
    if mask_batch != batch:
        raise ValueError(
            "images and masks must have the same batch length. "
            f"Got {batch} images and {mask_batch} masks."
        )
    if (mask_height, mask_width) != (height, width):
        raise ValueError(
            "images and masks must have the same spatial size. "
            f"Got {(height, width)} for images and {(mask_height, mask_width)} for masks."
        )

    return batch, height, width


def iter_fixed_windows(num_frames: int, window_size: int) -> Iterable[Tuple[int, int]]:
    validate_frame_count(num_frames)
    validate_window_size(window_size)

    start = 1
    while start < num_frames:
        end = min(start + window_size, num_frames)
        yield start, end
        start += window_size


def validate_frame_count(num_frames: int) -> int:
    if num_frames < 1:
        raise ValueError("At least one frame is required.")
    return num_frames


def select_keyframe_indices(
    num_frames: int,
    window_size: int,
    score_at: Callable[[int, int], float],
) -> List[int]:
    validate_frame_count(num_frames)
    validate_window_size(window_size)

    selected = [0]
    previous_pick = 0

    for start, end in iter_fixed_windows(num_frames, window_size):
        best_index = start
        best_score = None

        for candidate_index in range(start, end):
            score = float(score_at(previous_pick, candidate_index))
            if best_score is None or score > best_score:
                best_score = score
                best_index = candidate_index

        selected.append(best_index)
        previous_pick = best_index

    return selected


def build_hold_index_map(num_frames: int, keyframe_indices: Sequence[int]) -> List[int]:
    validate_frame_count(num_frames)

    if not keyframe_indices:
        raise ValueError("At least one keyframe index is required.")
    if keyframe_indices[0] != 0:
        raise ValueError("The first keyframe index must be 0.")

    hold_index_map = [0] * num_frames
    previous_keyframe = -1

    for keyframe_index in keyframe_indices:
        if keyframe_index <= previous_keyframe:
            raise ValueError("Keyframe indices must be strictly increasing.")
        if keyframe_index < 0 or keyframe_index >= num_frames:
            raise ValueError(
                f"Keyframe index {keyframe_index} is outside the valid range [0, {num_frames})."
            )
        previous_keyframe = keyframe_index

    for position, keyframe_index in enumerate(keyframe_indices):
        next_keyframe = (
            keyframe_indices[position + 1]
            if position + 1 < len(keyframe_indices)
            else num_frames
        )
        for frame_index in range(keyframe_index, next_keyframe):
            hold_index_map[frame_index] = keyframe_index

    return hold_index_map


def reduce_weighted_motion(
    magnitudes: Sequence[float], weights: Sequence[float], score_mode: str
) -> float:
    validate_score_mode(score_mode)

    if len(magnitudes) != len(weights):
        raise ValueError("magnitudes and weights must be the same length.")
    if not magnitudes:
        return 0.0

    weighted_values = [
        float(magnitude) * float(weight)
        for magnitude, weight in zip(magnitudes, weights)
    ]
    weight_sum = sum(float(weight) for weight in weights)

    if weight_sum == 0.0:
        return 0.0
    if score_mode == "mean":
        return sum(weighted_values) / weight_sum
    if score_mode == "sum":
        return sum(weighted_values)
    return max(weighted_values)
