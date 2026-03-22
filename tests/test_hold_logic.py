from __future__ import annotations

import unittest

from hold_logic import (
    build_hold_index_map,
    iter_fixed_windows,
    reduce_weighted_motion,
    select_keyframe_indices,
    validate_score_mode,
    validate_sequence_metadata,
)


class HoldLogicTests(unittest.TestCase):
    def test_n_equals_one_keeps_every_frame(self) -> None:
        selected = select_keyframe_indices(5, 1, lambda previous, candidate: 1.0)
        self.assertEqual(selected, [0, 1, 2, 3, 4])
        self.assertEqual(build_hold_index_map(5, selected), [0, 1, 2, 3, 4])

    def test_short_final_window_still_selects_one_frame(self) -> None:
        selected = select_keyframe_indices(8, 3, lambda previous, candidate: float(candidate))
        self.assertEqual(selected, [0, 3, 6, 7])

    def test_hold_map_matches_input_length(self) -> None:
        held = build_hold_index_map(9, [0, 4, 7])
        self.assertEqual(len(held), 9)
        self.assertEqual(held, [0, 0, 0, 0, 4, 4, 4, 7, 7])

    def test_ties_pick_earliest_candidate(self) -> None:
        selected = select_keyframe_indices(5, 4, lambda previous, candidate: 42.0)
        self.assertEqual(selected, [0, 1])

    def test_fixed_windows_are_stable(self) -> None:
        windows = list(iter_fixed_windows(10, 3))
        self.assertEqual(windows, [(1, 4), (4, 7), (7, 10)])

    def test_batch_mismatch_raises_clear_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "same batch length"):
            validate_sequence_metadata((4, 32, 32, 3), (3, 32, 32))

    def test_spatial_mismatch_raises_clear_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "same spatial size"):
            validate_sequence_metadata((4, 32, 32, 3), (4, 16, 32))

    def test_batch_mask_shape_is_not_misread_when_width_is_one(self) -> None:
        result = validate_sequence_metadata((2, 16, 1, 3), (2, 16, 1))
        self.assertEqual(result, (2, 16, 1))

    def test_score_mode_reductions_match_expected_values(self) -> None:
        magnitudes = [1.0, 3.0, 10.0]
        weights = [0.0, 0.5, 1.0]
        self.assertAlmostEqual(reduce_weighted_motion(magnitudes, weights, "mean"), 11.5 / 1.5)
        self.assertAlmostEqual(reduce_weighted_motion(magnitudes, weights, "sum"), 11.5)
        self.assertAlmostEqual(reduce_weighted_motion(magnitudes, weights, "max"), 10.0)

    def test_zero_mask_returns_zero_score(self) -> None:
        self.assertEqual(reduce_weighted_motion([2.0, 5.0], [0.0, 0.0], "mean"), 0.0)
        self.assertEqual(reduce_weighted_motion([2.0, 5.0], [0.0, 0.0], "sum"), 0.0)
        self.assertEqual(reduce_weighted_motion([2.0, 5.0], [0.0, 0.0], "max"), 0.0)

    def test_invalid_score_mode_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "score_mode"):
            validate_score_mode("median")


if __name__ == "__main__":
    unittest.main()
