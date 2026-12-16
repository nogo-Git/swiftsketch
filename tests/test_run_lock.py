import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_lock  # noqa: E402


class TestRunLock(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.d, ignore_errors=True)

    def test_acquire_release(self):
        ok, lock = run_lock.acquire(self.d, "A1", "drive A1", alive_fn=lambda l, m: True)
        self.assertTrue(ok)
        self.assertEqual((lock["host"], lock["pid"], lock["run"]), (socket.gethostname(), os.getpid(), "A1"))
        self.assertTrue(run_lock.held_by(self.d, "A1", os.getpid()))
        ok2, held = run_lock.acquire(self.d, "A1", "drive A1", alive_fn=lambda l, m: True)
        self.assertFalse(ok2)
        self.assertEqual(held["pid"], os.getpid())
        self.assertTrue(run_lock.release(self.d, "A1"))
        self.assertFalse(run_lock.path(self.d, "A1").exists())
        self.assertFalse(run_lock.release(self.d, "A1"))

    def test_stale_lock_replaced(self):
        run_lock.path(self.d, "A0").write_text('{"run": "A0", "host": "elsewhere", "pid": 1, "started": "x"}\n')
        ok, lock = run_lock.acquire(self.d, "A0", "drive A0", alive_fn=lambda l, m: False)
        self.assertTrue(ok)
        self.assertEqual(lock["pid"], os.getpid())

    def test_not_released_by_others(self):
        run_lock.path(self.d, "A0").write_text('{"run": "A0", "host": "elsewhere", "pid": 1, "started": "x"}\n')
        self.assertFalse(run_lock.release(self.d, "A0"))
        self.assertTrue(run_lock.path(self.d, "A0").exists())
        self.assertFalse(run_lock.held_by(self.d, "A0", 1))

    def test_alive_on_this_host(self):
        me = {"host": socket.gethostname(), "pid": os.getpid()}
        self.assertTrue(run_lock.alive(me, "python"))
        self.assertFalse(run_lock.alive(me, "no such marker xyz"))
        self.assertFalse(run_lock.alive({"host": socket.gethostname(), "pid": 999999999}, "python"))

    def test_broken_lock_blocks(self):
        run_lock.path(self.d, "A1").write_text("")
        ok, held = run_lock.acquire(self.d, "A1", "drive A1", alive_fn=lambda l, m: False)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
