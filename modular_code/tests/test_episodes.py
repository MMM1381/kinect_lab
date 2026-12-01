import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from kinect_pipeline.acquisition import Progress
from kinect_pipeline.episodes import Episodes, expanded_box, saved_box
from kinect_pipeline.overlay_masks import assign_masks


class EpisodeMaskTests(unittest.TestCase):
    def test_overlapping_masks_use_a_global_one_to_one_assignment(self):
        masks = np.zeros((2, 10, 10), dtype=bool)
        masks[0, 4:7, 1:7] = True
        masks[1, 4:7, 3:9] = True
        boxes = [[1, 4, 7, 7], [3, 4, 9, 7]]
        # ID 2 is closer to box 1, but that is the only mask containing ID 1.
        markers = [{"id": 2, "x": .4, "y": .5}, {"id": 1, "x": .2, "y": .5}]
        self.assertEqual(assign_masks(masks, markers, boxes), {0: 1, 1: 2})

    def test_prompt_centers_resolve_two_markers_in_both_masks(self):
        masks = np.ones((2, 10, 10), dtype=bool)
        boxes = [[1, 4, 7, 7], [3, 4, 9, 7]]
        markers = [{"id": 2, "x": .6, "y": .5}, {"id": 1, "x": .4, "y": .5}]
        self.assertEqual(assign_masks(masks, markers, boxes), {0: 1, 1: 2})
        masks[1, :, :7] = False
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            assign_masks(masks, markers, boxes)

    def test_zero_expansion_reuses_annotation_and_clips_sam_output(self):
        initial, padded, latest = [{"id": name, "camera_ids": ["1"]} for name in ("initial", "padded", "latest")]
        box = [5, 6, 13, 14]
        history = {
            "initial": {"1": {"id": "original", "shape": [24, 24], "masks": [{"object_id": 2, "box_xyxy": box}]}},
            "padded": {"1": {"id": "widened", "shape": [24, 24], "masks": [{
                "object_id": 2, "box_xyxy": [0, 0, 24, 24], "episode_update": {"expansion_percent": 30},
            }]}},
        }
        masks = Mock()
        masks.current.side_effect = lambda scene: history[scene["id"]]
        masks.overlays.capture.return_value = {"pose_id": "same-mount"}
        rgb = np.zeros((24, 24, 3), dtype=np.uint8)
        masks.reference.return_value = (rgb, {"camera_id": "1", "shape": [24, 24]})
        # Both masks spill beyond the annotation. Coverage should use only its interior.
        prior = np.zeros((24, 24), dtype=bool)
        prior[6:24, 5:23] = True
        masks.read_mask.return_value = prior
        masks.infer.return_value = (np.ones((1, 24, 24), dtype=bool), {"boxes": [box]})
        masks.publish_update.return_value = {"id": "refreshed"}
        processing = SimpleNamespace(overlay_masks=masks, lab=SimpleNamespace(store=None))
        episodes = Episodes(processing)
        progress = Progress()

        result = episodes.update({"id": "episode"}, [initial, padded, latest], 2, 0, progress)

        self.assertEqual(masks.infer.call_args.args[1], [box])
        published = masks.publish_update.call_args.args[2]
        expected = np.zeros_like(prior)
        expected[6:14, 5:13] = True
        np.testing.assert_array_equal(published, expected)
        self.assertEqual(result["updated"][0]["source_revision_id"], "original")
        self.assertEqual(result["updated"][0]["expansion_percent"], 0)
        self.assertEqual(result["updated"][0]["prior_mask_coverage"], 1.0)

    def test_legacy_box_storage_and_tight_fallback(self):
        mask = np.zeros((60, 80), dtype=bool)
        mask[25:29, 22:27] = True
        self.assertEqual(saved_box({"box_number": 1}, {"boxes": [[20, 23, 29, 30]]}, mask), [20, 23, 29, 30])
        self.assertEqual(saved_box({}, {}, mask), [22, 25, 27, 29])
        self.assertEqual(expanded_box(mask, 30), [10, 13, 39, 41])


if __name__ == "__main__":
    unittest.main()
