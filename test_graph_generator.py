"""Tests for graph generator."""

import unittest
import tempfile
import os
from datetime import datetime, timezone, timedelta
from graph_generator import GraphGenerator
from config import GRAPH_DIR


class TestGraphGenerator(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self.gen = GraphGenerator(output_dir=__import__("pathlib").Path(self._tmpdir))

    def tearDown(self):
        import shutil
        shutil.rmtree(self._tmpdir)

    def test_generate_vital_graph(self):
        now = datetime.now(timezone.utc)
        timestamps = [now + timedelta(seconds=i) for i in range(10)]
        values = [80.0 + i for i in range(10)]

        path = self.gen.generate_vital_graph(
            patient_id="PATIENT-001",
            timestamps=timestamps,
            values=values,
            vital="HR",
        )
        self.assertTrue(os.path.exists(str(path)))

    def test_generate_vital_graph_with_abnormal(self):
        now = datetime.now(timezone.utc)
        timestamps = [now + timedelta(seconds=i) for i in range(10)]
        values = [80.0] * 10
        abnormal = [False] * 5 + [True] * 5

        path = self.gen.generate_vital_graph(
            patient_id="PATIENT-001",
            timestamps=timestamps,
            values=values,
            vital="HR",
            abnormal_mask=abnormal,
        )
        self.assertTrue(os.path.exists(str(path)))

    def test_generate_combined_graph(self):
        sessions = {}
        now = datetime.now(timezone.utc)
        timestamps = [now + timedelta(seconds=i) for i in range(10)]
        for vital in ["HR", "SPO2", "RR", "TEMP_C", "BP_SYS", "BP_DIA"]:
            sessions[vital] = {
                "timestamps": timestamps,
                "values": [80.0] * 10,
                "abnormal_mask": [False] * 10,
                "unreliable_mask": [False] * 10,
            }

        path = self.gen.generate_combined_graph("PATIENT-001", sessions)
        self.assertTrue(os.path.exists(str(path)))

    def test_generate_event_timeline(self):
        now = datetime.now(timezone.utc)
        events = [
            {"timestamp": now, "vital": "HR", "value": 140.0,
             "severity": "critical", "level": 1},
        ]
        path = self.gen.generate_event_timeline("PATIENT-001", events)
        self.assertTrue(os.path.exists(str(path)))

    def test_generate_event_timeline_empty(self):
        path = self.gen.generate_event_timeline("PATIENT-001", [])
        self.assertTrue(os.path.exists(str(path)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
