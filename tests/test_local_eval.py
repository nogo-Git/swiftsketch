import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import local_eval as le  # noqa: E402


class TestLocalEval(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.home, self.local = self.tmp / "home", self.tmp / "local"
        for p in ("lists/mem50.txt", "runs/a/data.pt", "gen/a/s1000_g2.5/x.png", "gen/a/s2000_g2.5/x.png",
                  "done/a_s1000.json"):
            (self.home / p).parent.mkdir(parents=True, exist_ok=True)
            (self.home / p).write_text(p)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_mirror_link_publish(self):
        le.mirror(self.home, self.local)
        self.assertTrue((self.local / "lists").is_symlink())
        self.assertEqual((self.local / "runs/a/data.pt").read_text(), "runs/a/data.pt")
        (self.local / "gen/a/s3000_g2.5").mkdir(parents=True)
        (self.local / "gen/a/s3000_g2.5/x.png").write_text("new")
        (self.local / "gen/a/s2000_g2.5").mkdir(parents=True)  # local already: not linked
        self.assertEqual(le.link_missing(self.home, self.local, "gen"), 1)
        self.assertTrue((self.local / "gen/a/s1000_g2.5").is_symlink())
        self.assertEqual(le.link_missing(self.home, self.local, "done"), 1)
        self.assertTrue((self.local / "done/a_s1000.json").is_symlink())
        self.assertEqual(le.link_missing(self.home, self.local, "missing"), 0)
        (self.local / "report.md").write_text("r")
        le.publish(self.local, self.home)
        self.assertEqual((self.home / "gen/a/s3000_g2.5/x.png").read_text(), "new")
        self.assertEqual((self.home / "report.md").read_text(), "r")
        self.assertFalse((self.home / "lists").is_symlink())  # the links were not copied over the real ones
        self.assertEqual((self.home / "gen/a/s1000_g2.5/x.png").read_text(), "gen/a/s1000_g2.5/x.png")


if __name__ == "__main__":
    unittest.main()
