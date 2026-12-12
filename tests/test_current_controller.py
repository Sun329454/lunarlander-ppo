import tempfile
import unittest
from pathlib import Path

from lunarlander.current import load_profile, run_episode, main
from lunarlander.study_full_pipeline import read


class CurrentControllerTests(unittest.TestCase):
    def test_default_reproduces_saved_timeout_recovery_and_disabled_control(self):
        for disabled, success, timeout in ((False, 1, 0), (True, 0, 1)):
            _, protocol, study, _, config = load_profile(no_settle=disabled)
            result = run_episode(study, protocol, config, 201, 740017, (5, 2))
            self.assertEqual((result['success'], result['timeout']), (success, timeout))
            self.assertEqual(result['first_step'], 221)
            self.assertEqual(result['gate_entries'], 0 if disabled else 1)

    def test_enabled_default_preserves_known_regression(self):
        _, protocol, study, _, config = load_profile()
        result = run_episode(study, protocol, config, 204, 740077, (15, 2))
        self.assertEqual((result['success'], result['timeout']), (0, 1))
        self.assertEqual((result['gate_entries'], result['gate_releases']), (20, 19))

    def test_cli_default_enables_shutdown_and_matches_locked_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'episode'
            main(['--output', str(out), '--model', '201', '--seed', '840021', '--wind', '5', '--turbulence', '2'])
            result = read(out / 'result.json')
            self.assertTrue(result['shutdown_enabled'])
            self.assertTrue(result['matches_locked_test'])
            self.assertEqual(result['arm'], 'force_settle')
            self.assertEqual(result['result']['steps'], 276)
            with self.assertRaises(FileExistsError):
                main(['--output', str(out)])


if __name__ == '__main__':
    unittest.main()
