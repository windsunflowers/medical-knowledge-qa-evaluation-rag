import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rag_system.services.evaluation_dataset import load_local_questions


class LocalEvaluationDatasetTests(unittest.TestCase):
    def test_missing_dataset_reports_missing_file(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_local_questions(Path(directory))

    def test_manifest_cannot_escape_dataset_directory(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "active_benchmark.json").write_text(json.dumps({"file": "../secret.json"}))
            with self.assertRaises(ValueError):
                load_local_questions(path)
