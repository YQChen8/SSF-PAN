"""Start the SSF-PAN simulation controller or check its local installation."""

import argparse
from importlib.util import find_spec
from pathlib import Path
import sys

if __name__ == "__main__" and "--check" in sys.argv:
    sys.dont_write_bytecode = True

if __package__:
    from .ssfpan_config import ControllerConfig, DEFAULT_PLANNER
else:
    from ssfpan_config import ControllerConfig, DEFAULT_PLANNER


def local_path(value):
    return Path(value).expanduser().resolve()


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--check", action="store_true",
                        help="check files and Python modules without starting ROS or CUDA")
    parser.add_argument("--controller", choices=("neupan", "planner"), default="neupan",
                        help="use NeuPAN (default) or a Python planner in submit/answers")
    parser.add_argument("-f", "--file", dest="file_name",
                        help=f"planner filename for --controller planner (default: {DEFAULT_PLANNER})")
    parser.add_argument("--no-viewer", action="store_false", dest="viewer",
                        help="skip the Open3D window and keep publishing ROS data")
    for flag, label in (
        ("route", "reference waypoints for both controllers"),
        ("neupan-route", "initial waypoints for NeuPAN"),
        ("neupan-config", "NeuPAN planner YAML"),
        ("seg-checkpoint", "OGC segmentation weights"),
        ("dune-checkpoint", "override pan.dune_checkpoint in the NeuPAN YAML"),
    ):
        parser.add_argument("--" + flag, type=local_path, default=argparse.SUPPRESS, help=label)
    return parser


def main(file_name=None, *, check=False, **options):
    config = ControllerConfig(planner=DEFAULT_PLANNER if file_name is None else file_name,
                              **options)
    if config.controller == "neupan" and file_name is not None:
        print("NeuPAN is active. Use --controller planner to run the file selected by -f.",
              file=sys.stderr)

    errors = list(config.input_errors())
    if check:
        print(f"Controller: {config.controller}")
        if config.controller == "planner":
            print(f"Planner: {config.planner}")
        missing = [name for name in config.required_modules() if find_spec(name) is None]
        if missing:
            errors.append("Missing Python modules: " + ", ".join(missing))
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if check:
        print("Required files and Python modules found. ROS and CUDA were not started.")
        return 0

    if __package__:
        from .core import core
    else:
        from core import core
    core(config=config).publisher()
    return 0


if __name__ == "__main__":
    sys.exit(main(**vars(get_parser().parse_args())))
