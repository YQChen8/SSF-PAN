"""Exercise the launcher outside the checkout, without ROS or model weights."""

from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from submit.ssfpan_config import ControllerConfig, SUBMIT


class LauncherTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.cwd = Path(work.name)
        self.project = self.cwd / "test checkout"
        self.submit = self.project / "submit"
        self.submit.mkdir(parents=True)
        for file in ("run.py", "ssfpan_config.py"):
            shutil.copyfile(SUBMIT / file, self.submit / file)
        self.write("submit/ref_path_Town03.txt", "0 0 0\n1 0 0\n")
        self.write("utils/OGC/ckpt/best.pth.tar", "test placeholder")
        for name in (
            "submit/core.py",
            "submit/answers/example_motion_planner_mpc.py",
            "utils/OGC/models/segnet_carla.py",
            "utils/OGC/pointnet2/pointnet2.py",
            "utils/ros_numpy/src/ros_numpy/point_cloud2.py",
        ):
            self.write(name, "raise AssertionError('preflight imported runtime code')")
        self.stubs = self.cwd / "modules"
        self.stubs.mkdir()
        for module in ControllerConfig().required_modules():
            (self.stubs / (module + ".py")).write_text("raise AssertionError('unexpected import')")

    def write(self, filename, text):
        path = self.project / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def launch(self, *args, without_site=False):
        env = dict(os.environ, PYTHONPATH=str(self.stubs))
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        command = [sys.executable]
        if without_site:
            command.append("-S")
        return subprocess.run(
            [*command, str(self.submit / "run.py"), *args],
            cwd=self.cwd, env=env, capture_output=True, text=True, timeout=10,
        )

    def test_check_planner_is_read_only_and_skips_neupan(self):
        def snapshot():
            return {p: p.read_bytes() for p in self.cwd.rglob("*") if p.is_file()}

        before = snapshot()
        result = self.launch("--controller", "planner", "--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("example_motion_planner_mpc.py", result.stdout)
        self.assertEqual(snapshot(), before)

    @unittest.skipUnless(find_spec("yaml"), "NeuPAN needs PyYAML")
    def test_neupan_paths_and_yaml_settings(self):
        self.write("submit/ref_path_Town03_NeuPAN.txt", "1 2 0\n")
        self.write("utils/NeuPAN/neupan/__init__.py", "raise AssertionError()")
        self.write("utils/NeuPAN/example/dyna_obs/acker/planner_carla.yaml",
                   "pan:\n  iter_num: 2\n  dune_checkpoint: example/model/test.pth\n")
        result = self.launch("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn(str(self.project / "utils/NeuPAN/example/model/test.pth"), result.stderr)
        self.write("utils/NeuPAN/example/model/test.pth", "test placeholder")
        result = self.launch("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Controller: neupan", result.stdout)
        custom = self.write("custom.yaml", "pan: {iter_num: 4, dune_checkpoint: other.pth}")
        override = self.cwd / "checkpoint"
        override.write_text("test placeholder")
        config = ControllerConfig(neupan_config=custom, dune_checkpoint=override)
        self.assertEqual(config.pan_options(), {"iter_num": 4, "dune_checkpoint": str(override)})
        result = self.launch("--check", "--neupan-config", str(custom),
                             "--dune-checkpoint", "checkpoint")
        self.assertEqual(result.returncode, 0, result.stderr)
        custom.write_text("pan: [")
        result = self.launch("--check", "--neupan-config", str(custom))
        self.assertEqual(result.returncode, 1)
        self.assertIn("invalid YAML", result.stderr)

    def test_bad_inputs_reported_before_runtime_import(self):
        self.write("submit/ref_path_Town03.txt", "# pose\n0 nan 2\n")
        result = self.launch("--controller", "planner", "-f", "../other.py",
                             "--seg-checkpoint", "missing.pth")
        self.assertEqual(result.returncode, 1)
        self.assertIn("three finite numbers", result.stderr)
        self.assertIn("submit/answers", result.stderr)
        self.assertIn(str(self.cwd / "missing.pth"), result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    @unittest.skipUnless(find_spec("yaml"), "NeuPAN needs PyYAML")
    def test_no_obstacle_configuration_skips_dune(self):
        for limit in ("dune_max_num", "nrmp_max_num"):
            with self.subTest(limit=limit):
                path = self.write("custom.yaml", f"pan:\n  {limit}: 0\n")
                config = ControllerConfig(neupan_config=path)
                self.assertEqual(config.pan_options(), {limit: 0})

    def test_missing_modules_are_reported_without_importing_them(self):
        (self.stubs / "pointnet2_cuda.py").unlink()
        result = self.launch("--check", "--controller", "planner", without_site=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Missing Python modules: pointnet2_cuda", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_controller_switch_and_overrides(self):
        self.write("submit/answers/custom.py", "class motion_planner: pass")
        (self.cwd / "custom.txt").write_text("0 1 2\n")
        self.write("submit/core.py", """
class core:
    def __init__(self, *, config):
        assert config.controller == "planner"
        assert config.planner_path.name == "custom.py"
        assert config.route.name == "custom.txt"
        assert not config.viewer

    def publisher(self):
        print("started")
""")
        result = self.launch("--controller", "planner", "-f", "custom.py",
                             "--route", "custom.txt", "--no-viewer")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "started")


if __name__ == "__main__":
    unittest.main()
