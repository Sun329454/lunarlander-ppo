import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.make_touchdown_demos import source_study
from lunarlander.study_probe import sha


class DiagnosticPortabilityTests(unittest.TestCase):
    def test_packaged_source_replaces_original_machine_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'artifacts/axis_adaptive_v1'
            source.mkdir(parents=True)
            (source/'selected.json').write_text('{}')
            protocol = dict(source='Z:/old-machine/nonexistent',
                            source_hashes={'selected.json': sha(source/'selected.json')})
            with patch('scripts.make_touchdown_demos.ROOT', root):
                self.assertEqual(source_study(protocol), source)

    def test_override_must_match_original_input(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            (source/'selected.json').write_text('{}')
            protocol = dict(source_hashes={'selected.json': sha(source/'selected.json')})
            self.assertEqual(source_study(protocol, source), source)
            (source/'selected.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'Changed diagnostic input'):
                source_study(protocol, source)
