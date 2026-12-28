import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

import main
from classifier.threat_classifier import classify_threat, score_to_level
from nlp.text_analyzer import analyze_text


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self.addCleanup(self.client.close)

    def post(self, **fields):
        return self.client.post("/analyze", json={"report_id": "test", **fields})

    def test_no_match_needs_review(self):
        for text in ["Lunch at one", "موعد الاجتماع غدا"]:
            data = self.post(text=text).json()
            self.assertEqual(data["label"], "uncertain")
            self.assertTrue(data["needs_review"])
            self.assertEqual(data["score"], 0)
            self.assertIsNone(data["is_deepfake"])

    def test_bilingual_matches(self):
        for text in ["I will expose you", "رح أنشر صورك"]:
            data = self.post(text=text).json()
            self.assertEqual(data["label"], "blackmail")
            self.assertFalse(data["needs_review"])

    def test_missing_input(self):
        self.assertEqual(self.post(text="   ").status_code, 400)

    def test_thresholds(self):
        for points, level in [(0,"LOW"), (30,"LOW"), (31,"MEDIUM"), (60,"MEDIUM"), (61,"HIGH")]:
            self.assertEqual(score_to_level(points), level)

    def test_no_deepfake_points_or_override(self):
        text = analyze_text("hello", False)
        video = SimpleNamespace(error=None, is_explicit=True, explicit_confidence=0.8,
                                extracted_text="", is_deepfake=True)
        report = classify_threat(text, video_result=video)
        self.assertIsNone(report.error)
        self.assertFalse(report.forced_high)
        self.assertNotIn("video_deepfake", report.score_breakdown)

    def test_internal_errors_are_private(self):
        for target in ["nlp.text_analyzer.preprocess", "classifier.threat_classifier.calculate_score"]:
            with patch(target, side_effect=RuntimeError("private_value")), self.assertLogs(level="ERROR") as logs:
                response = self.post(text="hello")
                self.assertEqual(response.status_code, 500)
                self.assertNotIn("private_value", response.text + str(logs.output))

    def test_invalid_media(self):
        with patch("main._fetch_limited", return_value=b"bad image"):
            self.assertEqual(self.post(text="hello", image_url="mock").status_code, 422)

    def test_ocr_fallback_without_double_scoring(self):
        text = "I will expose you"
        expected = self.post(text=text).json()["score"]
        image = cv2.imencode(".png", np.zeros((100, 100, 3), dtype=np.uint8))[1].tobytes()
        with patch("main._fetch_limited", return_value=image), patch("media.image_analyzer.get_reader") as reader:
            reader.return_value.readtext.return_value = [(None, text, 0.95)]
            with self.assertNoLogs("main", level="INFO"):
                data = self.post(image_url="mock").json()
            self.assertEqual(data["extracted_text"], text)
            self.assertEqual(data["score"], expected)

    def test_temp_file_removed_on_failure(self):
        paths = []

        def fail(name):
            paths.append(Path(name))
            raise RuntimeError("video failed")

        with patch("media.video_analyzer.analyze_video", side_effect=fail):
            with self.assertRaises(RuntimeError):
                main._read_video(b"test")
        self.assertFalse(paths[0].exists())
