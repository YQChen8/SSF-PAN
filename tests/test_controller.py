"""Exercise ROS callback and controller wiring with in-memory test doubles."""

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import call, MagicMock, patch

from submit import ssfpan_config as config


class ControllerTests(unittest.TestCase):
    def setUp(self):
        # Keep module, import-path and CUDA environment changes local to each test.
        modules = {
            name: MagicMock() for name in (
                "numpy", "matplotlib", "cv2", "open3d", "ros_numpy", "rospy",
                "tf", "torch", "segnet_carla", "neupan", "sensor_msgs",
                "sensor_msgs.point_cloud2", "sensor_msgs.msg", "cv_bridge",
                "carla_msgs.msg", "derived_object_msgs.msg", "geometry_msgs.msg",
                "nav_msgs.msg", "visualization_msgs.msg",
            )
        }
        for context in (patch.dict(sys.modules, modules), patch.dict(os.environ),
                        patch.object(sys, "path", sys.path.copy())):
            context.start()
            self.addCleanup(context.stop)
        spec = importlib.util.spec_from_file_location("submit.core", config.SUBMIT / "core.py")
        self.runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.runtime)
        self.runtime.torch.load.assert_not_called()
        self.runtime.np.loadtxt.return_value = [MagicMock() for _ in range(4)]
        self.runtime.rospy.Publisher.side_effect = lambda *args, **kw: MagicMock()

    def test_default_neupan_keeps_the_full_scan_between_control_ticks(self):
        with patch.object(config.ControllerConfig, "pan_options", return_value={"iter_num": 2}):
            controller = self.runtime.core()
        self.assertTrue(controller.use_NeuPAN)
        self.runtime.o3d.visualization.Visualizer.assert_called_once()
        self.runtime.torch.load.assert_called_once_with(str(config.ControllerConfig.seg_checkpoint))
        sys.modules["neupan"].neupan.init_from_yaml.assert_called_once_with(
            str(config.ControllerConfig.neupan_config), pan={"iter_num": 2}
        )
        scan = MagicMock()
        controller.global_pc1_fg = scan
        controller.neupan_planner.return_value = ({(0, 0): 4.0, (1, 0): 0.2}, {"arrive": False})
        self.runtime.np.array.side_effect = lambda rows: {(i, 0): r[0] for i, r in enumerate(rows)}
        self.runtime.rospy.is_shutdown.side_effect = [False, False, True]
        controller.publisher()
        self.assertIs(controller.global_pc1_fg, scan)
        self.assertEqual(controller.neupan_planner.call_count, 2)
        self.assertEqual(scan.__getitem__.call_args_list,
                         [call((slice(None), slice(None, 2)))] * 2)
        for invocation in controller.neupan_planner.call_args_list:
            self.assertIs(invocation.args[1], scan.__getitem__.return_value.T)
        self.assertAlmostEqual(controller.output_control.throttle, 0.4)
        self.assertAlmostEqual(controller.output_control.steer, -0.1995)
        self.assertEqual(controller.pub_vel.publish.call_count, 2)

    def test_planner_mode_skips_neupan_and_viewer(self):
        with tempfile.TemporaryDirectory() as work, patch.object(config, "SUBMIT", Path(work)):
            answers = Path(work) / "answers"
            answers.mkdir()
            (answers / config.DEFAULT_PLANNER).write_text("""
class motion_planner:
    def __init__(self, shape, path):
        self.path = path

    def calculate_velocity(self, state, obstacles):
        return {(0, 0): -0.03, (1, 0): 0.2}
""")
            controller = self.runtime.core(config=config.ControllerConfig(
                controller="planner", viewer=False))
        sys.modules["neupan"].neupan.init_from_yaml.assert_not_called()
        self.runtime.o3d.visualization.Visualizer.assert_not_called()
        self.runtime.rospy.is_shutdown.side_effect = [False, True]
        controller.publisher()
        self.assertTrue(controller.output_control.reverse)
        self.assertEqual(controller.output_control.steer, 0.2)
        self.assertEqual(controller.output_control.brake, 1.0)
        controller.pub_vel.publish.assert_called_once_with(controller.output_control)

    def test_missing_transform_skips_projection(self):
        controller = MagicMock()
        self.runtime.tf.LookupException = LookupError
        self.runtime.tf.ConnectivityException = ConnectionError
        self.runtime.tf.ExtrapolationException = ValueError
        controller.listener.lookupTransform.side_effect = LookupError
        self.runtime.core.pc_callback(controller, MagicMock())
        self.runtime.rospy.loginfo_throttle.assert_called_once()
        self.runtime.tf.transformations.quaternion_matrix.assert_not_called()
        controller.segnet.assert_not_called()


if __name__ == "__main__":
    unittest.main()
