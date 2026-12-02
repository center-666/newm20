"""Offline deployment archive checks; no SSH, Docker, or remote writes."""
import hashlib
import importlib.util
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import zipfile

path = Path(__file__).resolve().parents[1] / "scripts/tools/server_training.py"
spec = importlib.util.spec_from_file_location("server_training_checks", path)
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.payload = {"scripts/tools/server_training.py": b"pass\n", "model.usd": b"test fixture"}

    def bundle(self, extra=None, bad_manifest=False):
        target = self.root / "source.zip"
        lines = [hashlib.sha256(value).hexdigest() + "  " + name for name, value in self.payload.items()]
        if bad_manifest:
            lines[0] = "0" * 64 + "  scripts/tools/server_training.py"
        with zipfile.ZipFile(target, "w") as z:
            for name, value in self.payload.items():
                z.writestr(name, value)
            z.writestr("SHA256SUMS", "\n".join(lines) + "\n")
            if extra:
                z.writestr(*extra)
        return target

    def test_valid_release_and_complete_manifest(self):
        archive = self.bundle()
        destination = self.root / "release"
        self.assertEqual(deploy.unpack_release(archive, deploy.digest(archive), destination), 2)
        self.assertEqual((destination / "model.usd").read_bytes(), self.payload["model.usd"])

    def test_wrong_archive_hash_stops_before_extraction(self):
        archive = self.bundle()
        destination = self.root / "release"
        with self.assertRaises(ValueError):
            deploy.unpack_release(archive, "0" * 64, destination)
        self.assertFalse(destination.exists())

    def test_existing_release_is_not_overwritten(self):
        archive = self.bundle()
        destination = self.root / "release"
        destination.mkdir()
        marker = destination / "user_file"
        marker.write_text("keep")
        with self.assertRaises(FileExistsError):
            deploy.unpack_release(archive, deploy.digest(archive), destination)
        self.assertEqual(marker.read_text(), "keep")

    def test_archive_parent_traversal_is_rejected(self):
        archive = self.bundle(("../outside", b"invalid"))
        with self.assertRaises(ValueError):
            deploy.unpack_release(archive, deploy.digest(archive), self.root / "release")
        self.assertFalse((self.root / "outside").exists())

    def test_archive_symlink_is_rejected(self):
        member = zipfile.ZipInfo("link")
        member.create_system = 3
        member.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive = self.bundle((member, b"../outside"))
        with self.assertRaises(ValueError):
            deploy.unpack_release(archive, deploy.digest(archive), self.root / "release")

    def test_missing_or_incorrect_manifest_coverage_is_rejected(self):
        archive = self.bundle(("unlisted.txt", b"extra"))
        with self.assertRaises(ValueError):
            deploy.unpack_release(archive, deploy.digest(archive), self.root / "unlisted")
        archive = self.bundle(bad_manifest=True)
        with self.assertRaises(ValueError):
            deploy.unpack_release(archive, deploy.digest(archive), self.root / "corrupt")

    def test_busy_gpu_stops_without_interfering_with_process(self):
        with patch.object(deploy.subprocess, "check_output", return_value="1234, other_training, 10000 MiB") as call:
            with self.assertRaisesRegex(RuntimeError, "already active"):
                deploy.check_resources()
        self.assertEqual(call.call_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
