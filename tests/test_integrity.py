import subprocess
import sys
import unittest
from lunarlander.paths import ROOT


class IntegrityChecks(unittest.TestCase):
    def test_historical_evidence_can_be_checked_after_source_changes(self):
        result=subprocess.run([sys.executable,'-m','scripts.check_integrity','--artifacts-only'],
                              cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('Verified',result.stdout)

