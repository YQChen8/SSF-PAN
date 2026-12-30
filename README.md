# SSF-PAN

**SSF-PAN: Semantic Scene Flow-Based Perception for Autonomous Navigation in Traffic Scenarios**

[IEEE Robotics and Automation Letters · 10(11), 12173–12180, 2025](https://doi.org/10.1109/LRA.2025.3619749) · [Free PDF](https://arxiv.org/pdf/2501.16754) · [Bibliographic record](https://dblp.dagstuhl.de/rec/journals/ral/ChenZHZ25.html) · [BibTeX](https://dblp.dagstuhl.de/rec/journals/ral/ChenZHZ25.html?view=bibtex) · [CARLA setup](#prepare-the-simulation)

This is the main repository for the **SSF-PAN** paper. When a vehicle moves through traffic, both its own motion and the motion of nearby vehicles change the LiDAR scan. SSF-PAN refines scene flow and motion segmentation in turn. Static points support odometry, while moving points tell the planner which obstacles to avoid.

> **Licenses vary by component.** The [root license](LICENSE.md) is MIT. NeuPAN uses GPLv3 or later, and OGC uses CC BY-NC-SA 4.0. [Review third-party code and model notices](THIRD_PARTY.md).

[![SSF-PAN graphical abstract showing LiDAR scene flow, obstacle segmentation, the ROS and CARLA navigation loop, and an overtaking maneuver](assets/ssf-pan-preview.png)](assets/ssf-pan-graphical-abstract.png)

[Full-resolution graphical abstract](assets/ssf-pan-graphical-abstract.png) · [System diagram from Figure 2](assets/ssf-pan-system.png) · [Full text](https://arxiv.org/html/2501.16754v1)

- **Navigation and perception** · This repository contains the CARLA simulation and controller.
- **Odometry and mapping** · [SSF-SLAM](https://github.com/YQChen8/SSF-SLAM) contains the ROS code for [Section V-A](https://arxiv.org/html/2501.16754v1#S5.SS1) of SSF-PAN.

## Explore the implementation

| Component | Where to start |
| --- | --- |
| ROS controller | [run.py](submit/run.py) selects NeuPAN or a planner from [answers](submit/answers). [core.py](submit/core.py) processes sensor data and publishes vehicle commands. |
| 3D perception | [Segmentation model](utils/OGC/models/segnet_carla.py) and [TFlow](utils/ActiveSceneFlow_CARLA/SceneFlowEstmation/TFlowV3_Occlussion.py) |
| Navigation | [NeuPAN](utils/NeuPAN) and its [CARLA configuration](utils/NeuPAN/example/dyna_obs/acker/planner_carla.yaml) |
| Simulation | [ROS bridge](bridge) and [traffic generator](testing/vehicle_random_generate.py) |

> [!NOTE]
> The default controller sends OGC foreground points to NeuPAN. This run uses segmentation only. TFlow is inactive. See the paper for the scene-flow experiments.

## Prepare the simulation

The original challenge environment uses Ubuntu 20.04, [ROS Noetic](https://wiki.ros.org/noetic/Installation/Ubuntu) and Python 3.8. The example below uses the CARLA 0.9.13 Python egg for Linux x86-64. Match it to your simulator and Python version.

```bash
git clone https://github.com/YQChen8/SSF-PAN.git
cd SSF-PAN
source /opt/ros/noetic/setup.bash
sudo apt-get install ros-noetic-carla-msgs ros-noetic-ackermann-msgs ros-noetic-derived-object-msgs ros-noetic-cv-bridge
python3 -m pip install numpy cvxpy ecos transforms3d pygame empy catkin-pkg rospkg
```

Optional [3DTrans visualizations](https://github.com/PJLab-ADG/3DTrans/tree/master/docs) are hosted upstream. The simulation and offline tests do not depend on Git LFS.

Install a CUDA-enabled PyTorch build compatible with [NeuPAN](utils/NeuPAN/pyproject.toml) and your CUDA toolkit. Install [OGC's dependencies](utils/OGC/requirements.txt) and build its [PointNet++ extension](utils/OGC/pointnet2/setup.py) in the same Python environment.

```bash
python3 -m pip install open3d opencv-python matplotlib -r utils/OGC/requirements.txt
python3 -m pip install cvxpylayers rich dill gctl==1.2 colorama
(cd utils/OGC/pointnet2 && python3 setup.py install)
```

### Configure the simulation

Run this block from the checkout root in each terminal. Set `CARLA_ROOT` to your simulator directory. The controller locates the bundled Python modules, routes and checkpoints relative to the checkout.

```bash
source /opt/ros/noetic/setup.bash
export CARLA_ROOT=/absolute/path/to/carla
export PROJECT="$PWD"
export CARLA_EGG="$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.13-py3.8-linux-x86_64.egg"
export PYTHONPATH="$CARLA_EGG:$CARLA_ROOT/PythonAPI/carla:${PYTHONPATH:-}"
```

The bridge [launch file](bridge/src/carla_ros_bridge/launch/test.launch) defaults to `grandprix`. The commands below use `Town03` to match the two bundled routes. Check the spawn point and the `vehicle.invs.mocam` blueprint in [car.json](bridge/src/carla_spawn_objects/config/car.json) against the vehicles available in your simulator. The optional traffic generator uses a separate fixed spawn point.

### Check the controller before starting CARLA

```bash
python3 submit/run.py --help
python3 submit/run.py --check
```

The read-only check validates route columns, input files, the NeuPAN checkpoint path and Python module discovery for the selected controller. It exits with status 1 if an input is missing. It does not start ROS, import your planner, load weights or test GPU and simulator compatibility. Use the same controller and path flags for the check and the run.

| Option | Default input |
| --- | --- |
| `--route` | [Town03 reference path](submit/ref_path_Town03.txt) for both controllers |
| `--neupan-route` | [Town03 initial path](submit/ref_path_Town03_NeuPAN.txt) for NeuPAN |
| `--neupan-config` | [NeuPAN CARLA YAML](utils/NeuPAN/example/dyna_obs/acker/planner_carla.yaml) |
| `--seg-checkpoint` | `utils/OGC/ckpt/best.pth.tar` |
| `--dune-checkpoint` | `pan.dune_checkpoint` in the YAML, resolved under `utils/NeuPAN` when relative |

Command-line paths are relative to your working directory. The `-f` option takes a trusted Python filename in [submit/answers](submit/answers). The launcher reads the YAML without editing it.

## Run CARLA and ROS

**Terminal 1 · Simulator**

```bash
cd "$CARLA_ROOT"
./CarlaUE4.sh
```

**Terminal 2 · ROS bridge**

Build the bridge once. Source its workspace in each new ROS terminal. Set `town` to match the route you selected.

```bash
cd "$PROJECT/bridge"
catkin_make
source devel/setup.bash
roslaunch carla_ros_bridge test.launch town:=Town03
```

If ROS cannot execute the [bridge node](bridge/src/carla_ros_bridge/src/carla_ros_bridge/bridge.py), check its executable bit with `ls -l` and set it with `chmod +x` if needed.

**Terminal 3 · Controller**

Start the default NeuPAN controller with the Open3D viewer. Add `--no-viewer` to skip the window while keeping the ROS publishers active.

```bash
cd "$PROJECT"
source bridge/devel/setup.bash
python3 submit/run.py
```

Use `--controller planner` to run the [MPC example](submit/answers/example_motion_planner_mpc.py) or select another file with `-f`. The [pure pursuit example](submit/answers/example_motion_planner_purepursuit.py) and [RDA planner](submit/answers/motion_planner.py) are alternatives. The RDA planner also needs `pathos`. Both controller modes run the OGC perception pipeline. The planner mode skips NeuPAN entirely.

```bash
python3 submit/run.py --controller planner --check
python3 submit/run.py --controller planner
# Or choose pure pursuit
python3 submit/run.py --controller planner -f example_motion_planner_purepursuit.py
```

**Optional · Add traffic**

Run the following from the project root in another configured terminal. [CONTROL_MODE](testing/vehicle_random_generate.py) selects how the additional vehicle moves.

```bash
python3 testing/vehicle_random_generate.py
```

### Earlier controller variants

The older `core_*.py` experiments are kept for reference. The PointRCNN variants need an external checkpoint. Set `SSF_PAN_POINTRCNN_CHECKPOINT` to that file. These experiments have separate dependency and model-loading assumptions, including a PointNet++ module outside the default setup. Use [run.py](submit/run.py) for the supported simulation entry point. The offline checks do not validate predictions from the legacy models.

## Offline tests

From the checkout root, run the launcher and callback tests with Python 3.8 or newer. Install PyYAML for the NeuPAN configuration test. The tests use temporary files and stand-ins for ROS, CUDA and the simulator.

```bash
python3 -B -m unittest discover -s tests -v
```

## Grand Prix Metaverse Autonomous Driving Challenge

The simulator setup and controller examples build on the [original challenge](https://contests.cis.um.edu.mo/meta_racing_2023). The challenge map is available via [Google Drive](https://drive.google.com/file/d/1mrN5Huq_dLB-yfFZw-MomFVwu-8GEwfn/view?usp=sharing) and [Baidu Pan](https://pan.baidu.com/s/1Jd10r2cOC9FVueip3ZMT_Q) (access code `absd`).

[![Grand Prix Metaverse Autonomous Driving Challenge video](assets/banner.png)](https://youtu.be/48-6jFwECa4)
