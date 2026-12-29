# SSF-PAN

**IEEE Robotics and Automation Letters · 2025** &nbsp; · &nbsp; [Paper](https://arxiv.org/abs/2501.16754) &nbsp; · &nbsp; [Perception and planning](submit/core.py) &nbsp; · &nbsp; [CARLA bridge](bridge/src/carla_ros_bridge/launch/test.launch)

SSF-PAN uses semantic scene flow to detect moving vehicles and plan a path through traffic without a prior map. This repository contains the CARLA and ROS simulation setup for studying how perception affects navigation.

## Explore the implementation

| Component | Where to start |
| --- | --- |
| ROS controller | [run.py](submit/run.py) loads a planner from [answers](submit/answers). [core.py](submit/core.py) processes sensor data and publishes vehicle commands. |
| 3D perception | [Segmentation model](utils/OGC/models/segnet_carla.py) and [TFlow](utils/ActiveSceneFlow_CARLA/SceneFlowEstmation/TFlowV3_Occlussion.py) |
| Navigation | [NeuPAN](utils/NeuPAN) and its [CARLA configuration](utils/NeuPAN/example/dyna_obs/acker/planner_carla.yaml) |
| Simulation | [ROS bridge](bridge) and [traffic generator](testing/vehicle_random_generate.py) |

> [!NOTE]
> The checked-in controller loads the segmentation checkpoint and enables NeuPAN. The TFlow model initialization is commented out. The default run therefore exercises a specific controller configuration. See the paper for the full scene-flow experiments.

## Prepare the simulation

The original challenge environment uses Ubuntu 20.04, [ROS Noetic](https://wiki.ros.org/noetic/Installation/Ubuntu) and Python 3.8. The example below uses the CARLA 0.9.13 Python egg for Linux x86-64. Match it to your simulator and Python version.

```bash
git clone https://github.com/YQChen8/SSF-PAN.git
cd SSF-PAN
source /opt/ros/noetic/setup.bash
sudo apt-get install ros-noetic-carla-msgs ros-noetic-ackermann-msgs ros-noetic-derived-object-msgs
python -m pip install numpy cvxpy transforms3d pygame empy catkin-pkg rospkg
```

For the perception and planning modules, use a CUDA-enabled PyTorch build compatible with [NeuPAN's dependencies](utils/NeuPAN/pyproject.toml). Install Open3D, OpenCV and the [OGC requirements](utils/OGC/requirements.txt). Build the [OGC PointNet++ extension](utils/OGC/pointnet2/setup.py) with a matching CUDA toolkit. The TFlow import also expects `lib.pointnet2_utils` from the [ActiveSceneFlow environment](utils/ActiveSceneFlow_CARLA).

```bash
python -m pip install open3d opencv-python matplotlib -r utils/OGC/requirements.txt
(cd utils/OGC/pointnet2 && python setup.py install)
```

### Match the paths and map to your machine

Set the following environment variables in each terminal that uses the simulator or controller. Run the block from the SSF-PAN repository root.

```bash
source /opt/ros/noetic/setup.bash
export CARLA_ROOT=/absolute/path/to/carla
export PROJECT="$PWD"
export CARLA_EGG="$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.13-py3.8-linux-x86_64.egg"
export PYTHONPATH="$CARLA_EGG:$CARLA_ROOT/PythonAPI/carla:$PROJECT/utils/NeuPAN:$PROJECT/utils/OGC/utils:$PROJECT/utils/OGC:$PYTHONPATH"
```

Before launching, adjust these settings in your local checkout.

1. In [core.py](submit/core.py), point the absolute import paths at `utils/ros_numpy/src`, `utils/ActiveSceneFlow_CARLA/SceneFlowEstmation` and `utils/OGC` under your checkout. Update the paths to the planner YAML and `submit/answers/` as well.
2. In [planner_carla.yaml](utils/NeuPAN/example/dyna_obs/acker/planner_carla.yaml), set `dune_checkpoint` to the absolute path of `utils/NeuPAN/example/model/carla_default/model_10000.pth`. The segmentation model loads `utils/OGC/ckpt/best.pth.tar` relative to the repository root.
3. The [launch file](bridge/src/carla_ros_bridge/launch/test.launch) defaults to `grandprix`. The controller reads [Town03 waypoints](submit/ref_path_Town03.txt) and a [Town03 NeuPAN route](submit/ref_path_Town03_NeuPAN.txt). Use a town, spawn point and route files that describe the same course.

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

Pass the filename explicitly. The default filename in `run.py` differs from the examples in `submit/answers/`.

```bash
cd "$PROJECT"
source bridge/devel/setup.bash
python submit/run.py -f example_motion_planner_mpc.py
```

The `-f` option selects the module to load. To use that module for control, set `self.use_NeuPAN = False` in your local `core.py`. The constructor still initializes NeuPAN. Choose the [MPC example](submit/answers/example_motion_planner_mpc.py), [pure pursuit example](submit/answers/example_motion_planner_purepursuit.py) or your [custom planner](submit/answers/motion_planner.py).

```bash
python submit/run.py -f example_motion_planner_purepursuit.py
```

**Optional · Add traffic**

Run the following from the project root in another configured terminal. [CONTROL_MODE](testing/vehicle_random_generate.py) selects how the additional vehicle moves.

```bash
python testing/vehicle_random_generate.py
```

## Grand Prix Metaverse Autonomous Driving Challenge

The simulator setup and controller examples build on the [original challenge](https://contests.cis.um.edu.mo/meta_racing_2023). The challenge map is available via [Google Drive](https://drive.google.com/file/d/1mrN5Huq_dLB-yfFZw-MomFVwu-8GEwfn/view?usp=sharing) and [Baidu Pan](https://pan.baidu.com/s/1Jd10r2cOC9FVueip3ZMT_Q) (access code `absd`).

[![Grand Prix Metaverse Autonomous Driving Challenge video](assets/banner.png)](https://youtu.be/48-6jFwECa4)
