# Autonomous Robotic Refuelling

**Anurag Shetye**
Bachelor's thesis, carried out at the Centre for Systems and Control, IIT Bombay, advised by Prof. Arpita Sinha (2026)

[Project page](https://anuragshetye.com/research/robotic-refuelling)

Refuelling by robot arm means reaching a fuel inlet in a cluttered workspace that a person may be moving through,
then making contact without forcing the structure being entered. This repository holds the motion pipeline for that
task, built and run in simulation on ROS 2 Jazzy and Gazebo Harmonic.

## Method

| Stage | What it does | File |
|---|---|---|
| Analytical inverse kinematics | Paden-Kahan subproblems give exact, constant-time solutions, with a selector that keeps the arm from jumping between solution branches | `refueling/kuka_refuel_ws/src/kuka_kr6_gazebo/scripts/ik_geometric.py` |
| STOMP | Gradient-free stochastic optimisation of smooth, collision-free gross motion | `refueling/stomp_collision.py` |
| Bubble strips | Deflects the path in real time around obstacles that appear after planning | `refueling/bubble_strips.py` |
| Admittance control | Yields to measured contact force during nozzle insertion | `refueling/admittance_controller.py`, `refueling/admittance_node.py` |

`refueling/refuel_mission.py` runs these as one mission that moves between configuration-space planning and
Cartesian tracking. The thesis is built around the UR5.

## Repository layout

```
refueling/                 refuelling pipeline (thesis work)
├── refuel_mission.py      mission runner
├── stomp_collision.py     trajectory optimisation
├── bubble_strips.py       reactive path deformation
├── admittance_*.py        force-compliant insertion
├── car_model.py           fuel inlet target and markers
├── animate_gazebo.py      Gazebo animation
└── kuka_refuel_ws/src/    ROS 2 packages: robot descriptions, worlds, launch files
obstacle/                  companion study of reactive obstacle-avoidance methods (see obstacle/README.md)
```

## Installation

Requirements: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, Python 3.12, and NumPy, SciPy and Matplotlib.

```bash
source /opt/ros/jazzy/setup.bash
cd refueling/kuka_refuel_ws
colcon build --symlink-install
source install/setup.bash
```

## Running

Start the UR5 simulation:

```bash
ros2 launch ur5_gazebo ur5_refuel.launch.py
```

In a second sourced terminal, from `refueling/`:

```bash
python3 refuel_mission.py --ros --robot ur5 --compliant   # force-compliant insertion
python3 refuel_mission.py --robot ur5                     # dry run without ROS
```

The mission runner also accepts `--robot kuka`, `kr8` and `ur20`, plus `--seed` and `--waypoints`.

## Citation

```bibtex
@misc{shetye2026refuelling,
  author = {Shetye, Anurag},
  title  = {Design of Robotic Arm for Autonomous Refueling Systems},
  note   = {Bachelor's thesis},
  year   = {2026}
}
```

## Licence

The code is released under the [MIT Licence](LICENSE). Robot meshes and descriptions under
`refueling/kuka_refuel_ws/src/` come from their respective vendors and ROS packages and keep their own terms.
