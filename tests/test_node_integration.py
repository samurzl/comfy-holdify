from __future__ import annotations

import importlib.util
import unittest
from unittest.mock import patch


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None


@unittest.skipUnless(HAS_TORCH and HAS_TORCHVISION, "torch and torchvision are required")
class NodeIntegrationTests(unittest.TestCase):
    def test_node_returns_held_batches_with_patched_scores(self) -> None:
        import torch
        import nodes

        images = torch.arange(5 * 8 * 8 * 3, dtype=torch.float32).reshape(5, 8, 8, 3)
        masks = torch.ones(5, 8, 8, dtype=torch.float32)
        node = nodes.MaskedRAFTKeyframeHold()

        score_windows = [
            [0.1, 0.9],
            [0.2, 0.7],
        ]

        with patch.object(nodes, "_resolve_device", return_value="cpu"), patch.object(
            nodes, "_score_window_candidates", side_effect=score_windows
        ):
            held_images, held_masks = node.hold_keyframes(
                images=images,
                masks=masks,
                window_size=2,
                score_mode="mean",
                raft_model="small",
                device="auto",
            )

        expected_indices = torch.tensor([0, 0, 2, 2, 4], dtype=torch.long)
        self.assertTrue(torch.equal(held_images, images.index_select(0, expected_indices)))
        self.assertTrue(torch.equal(held_masks, masks.index_select(0, expected_indices)))


if __name__ == "__main__":
    unittest.main()
