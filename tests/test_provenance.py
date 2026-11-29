import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from lunarlander.provenance import record_provenance


class ProvenanceChecks(unittest.TestCase):
    def test_clean_repository_ignores_its_own_generated_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            subprocess.run(['git','init',str(root)],check=True,capture_output=True)
            source=root/'source.py'; source.write_text('original\n')
            subprocess.run(['git','-C',str(root),'add','.'],check=True)
            subprocess.run(['git','-C',str(root),'-c','user.name=Test','-c',
                            'user.email=test@example.com','commit','-m','baseline'],check=True,capture_output=True)
            output=root/'generated'; output.mkdir()
            manifest=record_provenance(output,root=root,sources=[source])
            self.assertFalse(manifest['git_dirty'])

    def test_snapshot_matches_executed_dirty_source_even_outside_git_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'repository'
            root.mkdir()
            subprocess.run(['git','init',str(root)],check=True,capture_output=True)
            source=root/'source.py'
            source.write_text('original\n')
            subprocess.run(['git','-C',str(root),'add','.'],check=True)
            subprocess.run(['git','-C',str(root),'-c','user.name=Test','-c',
                            'user.email=test@example.com','commit','-m','baseline'],check=True,capture_output=True)
            source.write_text('modified\n')
            output=Path(directory)/'evaluation'
            output.mkdir()
            manifest=record_provenance(output,root=root,sources=[source])
            self.assertTrue(manifest['git_dirty'])
            self.assertEqual(len(manifest['git_commit']),40)
            self.assertEqual((output/'source'/'source.py').read_bytes(),source.read_bytes())
            self.assertEqual(manifest['source_sha256']['source.py'],hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertIn('numpy',manifest['versions'])
            self.assertEqual(json.loads((output/'provenance.json').read_text()),manifest)

