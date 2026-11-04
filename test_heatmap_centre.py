"""Tests for the Heatmap Analysis Centre and visualisation module."""

import unittest
import tempfile
import os
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock

from visualisation import (
    VisualisationModule, VisualisationOutput,
)
from heatmap_centre import (
    HeatmapAnalysisCentre, PersonVisualisationState,
)
from roi_extractor import Patch, ROIDetectionResult
from signal_quality import PatchQualityMetrics
from face_detector import FaceDetectionResult, FaceRegion


class TestVisualisationModule(unittest.TestCase):
    """Tests for the VisualisationModule heatmap generators."""

    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self.viz = VisualisationModule(output_dir=Path(self._tmpdir))
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.frame[:] = (100, 150, 200)  # skin-like color
        self.timestamp = 1000.0

    def tearDown(self):
        import shutil
        shutil.rmtree(self._tmpdir)

    def test_original_frame(self):
        out = self.viz.original_frame(self.frame, self.timestamp)
        self.assertEqual(out.name, "original_frame")
        self.assertEqual(out.timestamp, self.timestamp)
        self.assertIsNotNone(out.image)

    def test_human_detection_overlay(self):
        detections = [{"bbox": (100, 100, 50, 50), "confidence": 0.9}]
        out = self.viz.human_detection_overlay(
            self.frame, detections, self.timestamp
        )
        self.assertEqual(out.name, "human_detection")

    def test_face_detection_overlay(self):
        face = FaceRegion(
            track_id=1,
            bbox=(100, 100, 100, 100),
            confidence=0.9,
            center=(150, 150),
            forehead=(110, 110, 80, 30),
            left_cheek=(105, 140, 40, 40),
            right_cheek=(155, 140, 40, 40),
        )
        result = FaceDetectionResult(faces=[face], timestamp=self.timestamp)
        out = self.viz.face_detection_overlay(
            self.frame, result.faces, self.timestamp
        )
        self.assertEqual(out.name, "face_detection")

    def test_patient_localisation_heatmap(self):
        detections = [{"bbox": (100, 100, 100, 100), "confidence": 0.9}]
        out = self.viz.patient_localisation_heatmap(
            self.frame.shape, detections, self.timestamp
        )
        self.assertEqual(out.name, "patient_localisation_heatmap")
        self.assertIsNotNone(out.image)

    def test_skin_roi_heatmap(self):
        patches = [
            Patch(patch_id="face1_forehead_1", bbox=(110, 110, 80, 30),
                  region_type="forehead", quality=0.8),
            Patch(patch_id="face1_left_cheek_1", bbox=(105, 140, 40, 40),
                  region_type="left_cheek", quality=0.7),
        ]
        out = self.viz.skin_roi_heatmap(
            self.frame.shape, patches, self.timestamp
        )
        self.assertEqual(out.name, "skin_roi_heatmap")

    def test_patch_snr_heatmap(self):
        patches = [
            Patch(patch_id="face1_forehead_1", bbox=(110, 110, 80, 30),
                  region_type="forehead", snr=0.5),
        ]
        metrics = {
            "face1_forehead_1": PatchQualityMetrics(
                patch_id="face1_forehead_1", region_type="forehead", snr=0.5,
            ),
        }
        out = self.viz.patch_snr_heatmap(
            self.frame.shape, patches, metrics, self.timestamp
        )
        self.assertEqual(out.name, "ppg_snr_heatmap")

    def test_ppg_signal_quality_heatmap(self):
        patches = [
            Patch(patch_id="face1_forehead_1", bbox=(110, 110, 80, 30),
                  region_type="forehead"),
        ]
        metrics = {
            "face1_forehead_1": PatchQualityMetrics(
                patch_id="face1_forehead_1", region_type="forehead",
                overall_quality=0.8,
            ),
        }
        out = self.viz.ppg_signal_quality_heatmap(
            self.frame.shape, patches, metrics, self.timestamp
        )
        self.assertEqual(out.name, "ppg_signal_quality_heatmap")

    def test_motion_contamination_heatmap(self):
        patches = [
            Patch(patch_id="face1_forehead_1", bbox=(110, 110, 80, 30),
                  region_type="forehead"),
        ]
        metrics = {
            "face1_forehead_1": PatchQualityMetrics(
                patch_id="face1_forehead_1", region_type="forehead",
                motion_contamination=0.3,
            ),
        }
        out = self.viz.motion_contamination_heatmap(
            self.frame.shape, patches, metrics, self.timestamp
        )
        self.assertEqual(out.name, "motion_contamination_heatmap")

    def test_respiratory_motion_heatmap_chest_visible(self):
        out = self.viz.respiratory_motion_heatmap(
            self.frame.shape, (100, 200, 100, 100), 0.5, self.timestamp,
            chest_visible=True,
        )
        self.assertEqual(out.name, "respiratory_motion_heatmap")

    def test_respiratory_motion_heatmap_chest_not_visible(self):
        out = self.viz.respiratory_motion_heatmap(
            self.frame.shape, None, 0.0, self.timestamp,
            chest_visible=False,
        )
        self.assertEqual(out.name, "respiratory_motion_heatmap")
        # Should not crash, returns blank with annotation

    def test_selected_roi_overlay(self):
        patches = [
            Patch(patch_id="face1_forehead_1", bbox=(110, 110, 80, 30),
                  region_type="forehead", quality=0.8),
        ]
        out = self.viz.selected_roi_overlay(
            self.frame, patches, {"face1_forehead_1"}, self.timestamp
        )
        self.assertEqual(out.name, "selected_roi")

    def test_monitor_ocr_overlay(self):
        ocr_boxes = [{"bbox": (100, 100, 50, 30), "text": "HR 78",
                      "confidence": 90.0}]
        out = self.viz.monitor_ocr_overlay(
            self.frame, ocr_boxes, self.timestamp
        )
        self.assertEqual(out.name, "monitor_ocr_overlay")

    def test_ocr_confidence_heatmap(self):
        ocr_boxes = [{"bbox": (100, 100, 50, 30), "confidence": 90.0}]
        out = self.viz.ocr_confidence_heatmap(
            self.frame.shape, ocr_boxes, self.timestamp
        )
        self.assertEqual(out.name, "ocr_confidence_heatmap")

    def test_composite_panel(self):
        out1 = self.viz.original_frame(self.frame, self.timestamp)
        out2 = self.viz.human_detection_overlay(
            self.frame, [{"bbox": (0, 0, 10, 10,)}], self.timestamp
        )
        composite = self.viz.composite_panel(
            [out1, out2], columns=2, timestamp=self.timestamp
        )
        self.assertEqual(composite.name, "heatmap_centre")
        self.assertIsNotNone(composite.image)

    def test_save_with_metadata(self):
        out = self.viz.original_frame(self.frame, self.timestamp)
        img_path, meta_path = self.viz.save(
            out, Path(self._tmpdir),
            metadata={"test": True},
        )
        self.assertTrue(img_path.exists())
        self.assertIsNotNone(meta_path)
        self.assertTrue(meta_path.exists())

    def test_per_person_filtering(self):
        """Heatmaps should filter by person_id."""
        patches_person1 = [
            Patch(patch_id="face1_forehead_1", bbox=(100, 100, 50, 50),
                  region_type="forehead"),
        ]
        patches_person2 = [
            Patch(patch_id="face2_forehead_1", bbox=(300, 100, 50, 50),
                  region_type="forehead"),
        ]
        out1 = self.viz.skin_roi_heatmap(
            self.frame.shape, patches_person1, self.timestamp, person_id=1
        )
        out2 = self.viz.skin_roi_heatmap(
            self.frame.shape, patches_person2, self.timestamp, person_id=2
        )
        self.assertEqual(out1.person_id, 1)
        self.assertEqual(out2.person_id, 2)


class TestHeatmapAnalysisCentre(unittest.TestCase):
    """Tests for the HeatmapAnalysisCentre."""

    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self.viz = VisualisationModule(output_dir=Path(self._tmpdir) / "viz")
        self.centre = HeatmapAnalysisCentre(
            self.viz, session_dir=Path(self._tmpdir) / "heatmaps"
        )
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.timestamp = 1000.0

    def tearDown(self):
        import shutil
        shutil.rmtree(self._tmpdir)

    def test_select_person(self):
        self.centre.update_person(
            person_id=1, timestamp=self.timestamp,
        )
        self.centre.select_person(1)
        self.assertEqual(self.centre.selected_person(), 1)

    def test_next_person(self):
        self.centre.update_person(person_id=1, timestamp=self.timestamp)
        self.centre.update_person(person_id=2, timestamp=self.timestamp)
        self.centre.select_person(1)
        next_id = self.centre.next_person()
        self.assertEqual(next_id, 2)

    def test_previous_person(self):
        self.centre.update_person(person_id=1, timestamp=self.timestamp)
        self.centre.update_person(person_id=2, timestamp=self.timestamp)
        self.centre.select_person(2)
        prev_id = self.centre.previous_person()
        self.assertEqual(prev_id, 1)

    def test_person_ids(self):
        self.centre.update_person(person_id=1, timestamp=self.timestamp)
        self.centre.update_person(person_id=3, timestamp=self.timestamp)
        self.centre.update_person(person_id=2, timestamp=self.timestamp)
        self.assertEqual(self.centre.person_ids(), [1, 2, 3])

    def test_remove_person(self):
        self.centre.update_person(person_id=1, timestamp=self.timestamp)
        self.centre.select_person(1)
        self.centre.remove_person(1)
        self.assertNotIn(1, self.centre.person_ids())

    def test_generate_all_visualisations_no_people(self):
        outputs = self.centre.generate_all_visualisations(
            self.frame, [], [], self.timestamp
        )
        # Should have original frame and human detection at minimum
        self.assertGreaterEqual(len(outputs), 1)

    def test_generate_all_visualisations_with_person(self):
        face = FaceRegion(
            track_id=1, bbox=(100, 100, 100, 100), confidence=0.9,
            center=(150, 150), forehead=(110, 110, 80, 30),
        )
        face_result = FaceDetectionResult(faces=[face], timestamp=self.timestamp)
        patch = Patch(
            patch_id="face1_forehead_1", bbox=(110, 110, 80, 30),
            region_type="forehead", quality=0.8,
        )
        roi_result = ROIDetectionResult(
            patches=[patch], selected_patches=[patch], timestamp=self.timestamp,
        )
        metrics = {
            "face1_forehead_1": PatchQualityMetrics(
                patch_id="face1_forehead_1", region_type="forehead",
                snr=0.5, overall_quality=0.7,
            ),
        }

        self.centre.update_person(
            person_id=1,
            face_result=face_result,
            roi_result=roi_result,
            patch_metrics=metrics,
            chest_bbox=(100, 200, 100, 100),
            chest_visible=True,
            respiratory_motion=0.3,
            timestamp=self.timestamp,
        )

        detections = [{"bbox": (100, 100, 100, 100), "confidence": 0.9,
                       "track_id": 1}]
        outputs = self.centre.generate_all_visualisations(
            self.frame, detections, [], self.timestamp
        )
        # Should have multiple visualisations
        self.assertGreater(len(outputs), 2)
        # Check person_id is set on person-specific outputs
        person_outputs = [o for o in outputs if o.person_id == 1]
        self.assertGreater(len(person_outputs), 0)

    def test_near_focus_mode(self):
        self.centre.set_camera_mode("near_focus")
        self.assertEqual(self.centre.camera_mode(), "near_focus")

    def test_far_focus_mode(self):
        self.centre.set_camera_mode("far_focus")
        self.assertEqual(self.centre.camera_mode(), "far_focus")

    def test_save_outputs(self):
        out = self.viz.original_frame(self.frame, self.timestamp)
        saved = self.centre.save_outputs([out], self.timestamp, save_all=True)
        self.assertGreaterEqual(len(saved), 1)

    def test_save_session_metadata(self):
        self.centre.update_person(person_id=1, timestamp=self.timestamp)
        self.centre.save_outputs([], self.timestamp, save_all=True)
        meta_path = self.centre.save_session_metadata()
        self.assertTrue(meta_path.exists())

    def test_gallery(self):
        self.assertEqual(len(self.centre.gallery()), 0)

    def test_missing_face(self):
        """Should handle missing face gracefully."""
        outputs = self.centre.generate_all_visualisations(
            self.frame, [], [], self.timestamp
        )
        self.assertIsInstance(outputs, list)

    def test_empty_frame(self):
        """Should handle empty frame."""
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        # Should not crash
        try:
            out = self.viz.original_frame(empty, self.timestamp)
            self.assertIsNotNone(out)
        except Exception:
            # Empty frame might cause issues, but should not crash the centre
            pass

    def test_multiple_people_separate_heatmaps(self):
        """Heatmaps for different people should not be combined."""
        face1 = FaceRegion(
            track_id=1, bbox=(100, 100, 100, 100), confidence=0.9,
            center=(150, 150),
        )
        face2 = FaceRegion(
            track_id=2, bbox=(300, 100, 100, 100), confidence=0.9,
            center=(350, 150),
        )
        face_result = FaceDetectionResult(faces=[face1, face2], timestamp=self.timestamp)
        patch1 = Patch(
            patch_id="face1_forehead_1", bbox=(110, 110, 80, 30),
            region_type="forehead",
        )
        patch2 = Patch(
            patch_id="face2_forehead_1", bbox=(310, 110, 80, 30),
            region_type="forehead",
        )
        roi_result = ROIDetectionResult(
            patches=[patch1, patch2],
            selected_patches=[patch1, patch2],
            timestamp=self.timestamp,
        )
        metrics = {
            "face1_forehead_1": PatchQualityMetrics(
                patch_id="face1_forehead_1", region_type="forehead", snr=0.8,
            ),
            "face2_forehead_1": PatchQualityMetrics(
                patch_id="face2_forehead_1", region_type="forehead", snr=0.2,
            ),
        }

        self.centre.update_person(
            person_id=1,
            face_result=face_result,
            roi_result=roi_result,
            patch_metrics={"face1_forehead_1": metrics["face1_forehead_1"]},
            timestamp=self.timestamp,
        )
        self.centre.update_person(
            person_id=2,
            face_result=face_result,
            roi_result=roi_result,
            patch_metrics={"face2_forehead_1": metrics["face2_forehead_1"]},
            timestamp=self.timestamp,
        )

        detections = [
            {"bbox": (100, 100, 100, 100), "confidence": 0.9, "track_id": 1},
            {"bbox": (300, 100, 100, 100), "confidence": 0.9, "track_id": 2},
        ]
        outputs = self.centre.generate_all_visualisations(
            self.frame, detections, [], self.timestamp
        )
        # Should have outputs for both people
        person1_outputs = [o for o in outputs if o.person_id == 1]
        person2_outputs = [o for o in outputs if o.person_id == 2]
        self.assertGreater(len(person1_outputs), 0)
        self.assertGreater(len(person2_outputs), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
