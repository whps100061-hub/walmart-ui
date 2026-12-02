import sys
from pathlib import Path
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_ui
from scripts.publish_prepared_levels import publish


class PythonEntryTests(unittest.TestCase):
    def test_public_launcher(self):
        with patch.object(sys, 'argv', ['run_ui.py', '--mode', 'public', '--port', '8503']), patch('run_ui.subprocess.call', return_value=0) as call:
            self.assertEqual(run_ui.main(), 0)
        command = call.call_args.args[0]
        self.assertEqual(command[0], sys.executable)
        self.assertTrue(command[4].replace('\\', '/').endswith('public_app/streamlit_app.py'))
        self.assertIn('--server.port=8503', command)

    def test_reject_wrong_publication_target(self):
        with patch('scripts.publish_prepared_levels.git', return_value='https://github.com/other/project.git'):
            with self.assertRaises(ValueError): publish(Path('.'), Path('.'), dry_run=True)


if __name__ == '__main__':
    unittest.main()
