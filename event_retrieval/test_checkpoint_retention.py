"""Checkpoint publication must preserve older epochs, including failed saves."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .checkpoint import retain_epoch, save_epoch


class RetentionTests(unittest.TestCase):
    def test_epochs_latest_legacy_and_failed_save(self):
        root = Path('/dss/mcmlscratch/04/ge75vid2/tmp')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            run = Path(tmp)
            # A previous run may have a regular latest file; retain it before resume.
            (run / 'latest.pt').write_bytes(b'epoch1')
            retain_epoch(run, 1)
            self.assertEqual((run / 'epoch_0001.pt').read_bytes(), b'epoch1')
            def write(path, towers, backbone, optimizer, epoch, config):
                path.write_bytes(f'epoch{epoch}'.encode())
            with patch('event_retrieval.checkpoint.save', side_effect=write):
                save_epoch(run, None, None, None, 2, {})
                self.assertTrue((run / 'latest.pt').is_symlink())
                self.assertEqual((run / 'latest.pt').readlink(), Path('epoch_0002.pt'))
                self.assertEqual((run / 'latest.pt').read_bytes(), b'epoch2')
                self.assertEqual((run / 'epoch_0001.pt').read_bytes(), b'epoch1')
                with self.assertRaises(FileExistsError):
                    save_epoch(run, None, None, None, 2, {})
            with patch('event_retrieval.checkpoint.save', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    save_epoch(run, None, None, None, 3, {})
            self.assertEqual((run / 'latest.pt').read_bytes(), b'epoch2')
            self.assertFalse((run / '.latest.pt.link.tmp').exists())
