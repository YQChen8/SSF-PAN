"""Resolve inputs for the CARLA controller without starting ROS or CUDA."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Optional


SUBMIT = Path(__file__).resolve().parent
UTILS = SUBMIT.parent / "utils"
NEUPAN = UTILS / "NeuPAN"
OGC = UTILS / "OGC"
RDA = UTILS / "RDA_planner"
ROS_NUMPY = UTILS / "ros_numpy" / "src"
DEFAULT_PLANNER = "example_motion_planner_mpc.py"


def readable_file(path):
    try:
        return path.is_file() and os.access(path, os.R_OK) and path.stat().st_size > 0
    except OSError:
        return False


def check_route(path):
    """Check the three numeric columns expected by the controller."""
    rows = 0
    with path.open(encoding="utf-8") as route:
        for line_number, line in enumerate(route, 1):
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            try:
                valid = len(fields) == 3 and all(math.isfinite(float(v)) for v in fields)
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(f"{path}:{line_number} expected three finite numbers")
            rows += 1
    if not rows:
        raise ValueError(f"{path} contains no waypoints")


@dataclass(frozen=True)
class ControllerConfig:
    controller: str = "neupan"
    planner: str = DEFAULT_PLANNER
    viewer: bool = True
    route: Path = SUBMIT / "ref_path_Town03.txt"
    neupan_route: Path = SUBMIT / "ref_path_Town03_NeuPAN.txt"
    neupan_config: Path = NEUPAN / "example/dyna_obs/acker/planner_carla.yaml"
    seg_checkpoint: Path = OGC / "ckpt/best.pth.tar"
    dune_checkpoint: Optional[Path] = None

    @property
    def planner_path(self):
        name = Path(self.planner)
        if name.name != self.planner or name.suffix != ".py":
            raise ValueError("--file must name a .py file in submit/answers")
        return SUBMIT / "answers" / name

    def pan_options(self):
        """Preserve every YAML pan setting and resolve the DUNE checkpoint."""
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("Install PyYAML to read the NeuPAN configuration") from exc
        with self.neupan_config.open(encoding="utf-8") as stream:
            try:
                config = yaml.safe_load(stream)
            except yaml.YAMLError as exc:
                raise ValueError(f"{self.neupan_config} is invalid YAML: {exc}") from exc
        if not isinstance(config, dict) or not isinstance(config.get("pan"), dict):
            raise ValueError(f"{self.neupan_config} must contain a pan mapping")
        pan = config["pan"]
        # NeuPAN disables its DUNE layer when either obstacle limit is zero.
        if pan.get("dune_max_num") == 0 or pan.get("nrmp_max_num") == 0:
            return pan
        checkpoint = self.dune_checkpoint
        if checkpoint is None:
            value = pan.get("dune_checkpoint")
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing pan.dune_checkpoint in {self.neupan_config}")
            checkpoint = NEUPAN / Path(value).expanduser()
        checkpoint = checkpoint.resolve()
        if not readable_file(checkpoint):
            raise ValueError(f"Missing, unreadable or empty DUNE checkpoint: {checkpoint}")
        return dict(pan, dune_checkpoint=str(checkpoint))

    def input_errors(self):
        """Validate selected inputs before any checkpoint load or training prompt."""
        routes = [self.route]
        files = [
            self.seg_checkpoint,
            OGC / "models/segnet_carla.py",
            OGC / "pointnet2/pointnet2.py",
            ROS_NUMPY / "ros_numpy/point_cloud2.py",
        ]
        if self.controller == "neupan":
            routes.append(self.neupan_route)
            files.append(NEUPAN / "neupan/__init__.py")
            try:
                self.pan_options()
            except (OSError, ValueError) as exc:
                yield str(exc)
        else:
            try:
                files.append(self.planner_path)
            except ValueError as exc:
                yield str(exc)
            if self.planner == "motion_planner.py":
                files.append(RDA / "RDA_planner/mpc.py")
        for path in routes:
            try:
                check_route(path)
            except (OSError, ValueError) as exc:
                yield str(exc)
        for path in files:
            if not readable_file(path):
                yield f"Missing, unreadable or empty file: {path}"

    def required_modules(self):
        """Top-level imports only, so discovery does not execute runtime code."""
        modules = [
            "rospy", "tf", "carla_msgs", "cv_bridge", "derived_object_msgs",
            "geometry_msgs", "nav_msgs", "sensor_msgs", "visualization_msgs",
            "numpy", "matplotlib", "cv2", "open3d", "torch", "pointnet2_cuda",
        ]
        if self.controller == "neupan":
            modules.extend(["cvxpy", "cvxpylayers", "ecos", "gctl", "rich", "colorama"])
        elif self.planner in (DEFAULT_PLANNER, "motion_planner.py"):
            modules.extend(["cvxpy", "ecos"])
            if self.planner == "motion_planner.py":
                modules.append("pathos")
        return modules
