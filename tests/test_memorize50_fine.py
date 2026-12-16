import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import memorize50 as m  # noqa: E402

# memorize50_fine (like memorize50_lr / memorize50_arch) sets memorize50's module state on import; the test
# modules are all imported before any test runs, so keep the state as it was and apply ours per test
PATCHED = ("OUT", "CONDS", "STEPS", "G1_STEPS", "TOTAL", "model_path", "TRAIN_FLAGS")
_before = {k: getattr(m, k) for k in PATCHED}
import memorize50_fine as mf  # noqa: E402

_mine = {k: getattr(m, k) for k in PATCHED}
_mine["OUT"] = mf.OUT
for _k, _v in _before.items():
    setattr(m, _k, _v)


class Patched(unittest.TestCase):
    def setUp(self):
        saved = {k: getattr(m, k) for k in PATCHED}
        for k, v in _mine.items():
            setattr(m, k, v)
        self.addCleanup(lambda: [setattr(m, k, v) for k, v in saved.items()])


class TestSettings(Patched):
    def test_conds(self):
        self.assertEqual(set(mf.CONDS), {"A1_layer2", "A0_layer4"})
        self.assertEqual(mf.CONDS["A1_layer2"]["shape"], (512, 28, 28))
        self.assertEqual(mf.CONDS["A0_layer4"]["shape"], (1024, 14, 14))
        self.assertEqual(mf.CONDS["A1_layer2"]["index"], 2)
        self.assertEqual(mf.CONDS["A0_layer4"]["index"], 3)

    def test_training(self):
        self.assertEqual(mf.FLAGS[mf.FLAGS.index("--lr") + 1], "2e-5")
        self.assertEqual(mf.BRANCH_LR, 1e-4)
        self.assertEqual(m.STEPS, (0, 1000, 2000, 3000, 5000, 10000))
        self.assertEqual(m.TOTAL, 10000)
        self.assertTrue(str(mf.INIT).endswith("cond_iii/milestones/model000010000.pt"))
        self.assertEqual(mf.model_path("A1_layer2", 0).parent.name, "init")
        self.assertEqual(mf.model_path("A1_layer2", 1000).name, "model000001000.pt")
        flags = mf.data_flags("A0_layer4")
        self.assertIn(str(mf.INIT), flags)
        self.assertEqual(flags[flags.index("--data_root") + 1], str(mf.CONDS["A0_layer4"]["root"]))


class TestPacking(unittest.TestCase):
    def test_roundtrip(self):
        import torch

        for shape in ((512, 28, 28), (1024, 14, 14)):
            coarse = torch.randn(*mf.COARSE)
            fine = torch.randn(*shape)
            packed = mf.pack(coarse, fine)
            self.assertEqual(packed.shape[1:], (14, 14))
            a, b = mf.unpack(packed[None], shape)
            self.assertTrue(torch.equal(a[0], coarse))
            self.assertTrue(torch.equal(b[0], fine))

    def test_sincos(self):
        import torch

        p = mf.sincos2d(28, 28, 512)
        self.assertEqual(tuple(p.shape), (784, 1, 512))
        flat = p[:, 0]
        self.assertEqual(len({tuple(r.round(decimals=4).tolist()) for r in flat}), 784)
        self.assertTrue(torch.all(flat.abs() <= 1))


class TestModel(Patched):
    def setUp(self):
        super().setUp()
        sys.path.insert(0, str(ROOT / "SwiftSketch"))
        cwd = os.getcwd()
        os.chdir(ROOT / "SwiftSketch")
        self.addCleanup(os.chdir, cwd)

    def small(self, fine):
        from ncond.model_n import SwiftSketchN

        kw = dict(image_features_type="CLIPMiddle_layer4", latent_dim=64, ff_size=128, num_layers=2, num_heads=4,
                  dropout=0.1, cond_mode="image", cond_mask_prob=0.1, arch="trans_dec", emb_trans_dec=0)
        if fine:
            return mf.fine_class()([16, 24], (512, 28, 28), **kw)
        return SwiftSketchN([16, 24], **kw)

    def test_zero_branch_is_the_base(self):
        import torch

        torch.manual_seed(0)
        base = self.small(False).eval()
        fine = self.small(True).eval()
        missing, unexpected = fine.load_state_dict(base.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(missing and all(k.startswith("fine_") for k in missing))
        x = torch.randn(3, 16, 4, 2)
        t = torch.tensor([0, 10, 49])
        coarse = torch.randn(3, 1024, 14, 14)
        packed = torch.stack([mf.pack(c, torch.randn(512, 28, 28)) for c in coarse])
        with torch.no_grad():
            self.assertLess((base(x, t, coarse) - fine(x, t, packed)).abs().max().item(), 1e-5)
            self.assertLess((base(x, t, coarse, uncond=True) - fine(x, t, packed, uncond=True)).abs().max().item(),
                            1e-5)
            fine.fine_out[0].weight.add_(0.1)
            self.assertGreater((base(x, t, coarse) - fine(x, t, packed)).abs().max().item(), 1e-4)
        self.assertEqual(mf.branch_norms(fine)[1], 0.0)
        self.assertGreater(mf.branch_norms(fine)[0], 0.0)


class TestLocalSaves(Patched):
    def setUp(self):
        super().setUp()
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())
        self.saved = (mf.OUT, mf.LOCAL)
        mf.OUT, mf.LOCAL = self.tmp / "home", self.tmp / "local"
        self.addCleanup(self.restore)

    def restore(self):
        import shutil
        mf.OUT, mf.LOCAL = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def touch(self, path, age=60):
        import time
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name)
        t = time.time() - age
        os.utime(path, (t, t))

    def test_flags(self):
        f = mf.data_flags("A1_layer2", local=True)
        self.assertEqual(f[f.index("--save_dir") + 1], str(mf.LOCAL / "runs/A1_layer2"))
        self.assertEqual(f[f.index("--cache_path_dir") + 1], str(mf.OUT / "runs/A1_layer2"))
        self.assertNotIn("--cache_path_dir", mf.data_flags("A1_layer2"))

    def test_seed_local(self):
        home = mf.OUT / "runs/A1_layer2"
        for name in ("model000000050.pt", "opt000000050.pt", "model000001000.pt"):
            self.touch(home / name)
        self.assertEqual(mf.seed_local("A1_layer2"), 50)  # model 1000 has no opt: not a resume point
        self.assertTrue((mf.local_dir("A1_layer2") / "opt000000050.pt").exists())
        self.assertIsNone(mf.seed_local("A1_layer2"))  # not again once the local dir has one

    def test_sync_home(self):
        loc, home = mf.local_dir("A0_layer4"), mf.OUT / "runs/A0_layer4"
        home.mkdir(parents=True)
        for name in ("model000001000.pt", "opt000001000.pt", "model000004000.pt", "opt000004000.pt",
                     "args.json", "loss.csv"):
            self.touch(loc / name)
        self.touch(loc / "model000002000.pt", age=0)
        self.touch(loc / "opt000002000.pt", age=0)  # just saved: not yet
        (home / "STOP").write_text("why\n")
        copied = mf.sync_home("A0_layer4", last_loss=[0.0])
        self.assertEqual(copied, [1000])
        self.assertTrue((home / "model000001000.pt").exists())
        self.assertFalse((home / "opt000001000.pt").exists())
        self.assertFalse((home / "model000004000.pt").exists())  # not a planned save point
        self.assertTrue((home / "args.json").exists() and (home / "loss.csv").exists())
        self.assertTrue((loc / "STOP").exists())
        self.assertEqual(mf.sync_home("A0_layer4", last_loss=[0.0]), [])


class TestStopRules(unittest.TestCase):
    def test_outline_drop_is_memorize50_lr(self):
        import memorize50_lr as ml

        self.assertTrue(ml.outline_drop({16: 0.7, 24: 0.7, 32: 0.7}, {16: 0.45, 24: 0.5, 32: 0.5}))
        self.assertFalse(ml.outline_drop({16: 0.7, 24: 0.7, 32: 0.7}, {16: 0.6, 24: 0.6, 32: 0.6}))


if __name__ == "__main__":
    unittest.main()
