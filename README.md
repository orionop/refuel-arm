<p align="center">
  <img src="assets/station.webp" width="100%" alt="UR20 arm beside a fuel dispenser and a parked car at a simulated fuel station in Gazebo">
  <br>
  <sub>The refuelling station in Gazebo, with a UR20 between the dispenser and the car</sub>
</p>

<h1 align="center">Design of Robotic Arm for Autonomous Refueling Systems</h1>

<p align="center">
  Motion pipeline for a 6-DoF arm that refuels a car, from planning to nozzle insertion
</p>

<h3 align="center">Anurag Shetye<sup>1</sup>, &nbsp;Arpita Sinha<sup>1</sup></h3>

<p align="center">
  <sup>1</sup>Centre for Systems and Control, Indian Institute of Technology Bombay
</p>

<p align="center">
  <a href="https://anuragshetye.com/research/robotic-refuelling">Project page</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#running">Running</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a> &nbsp;·&nbsp;
  <a href="#license">License</a>
</p>

Refuelling by robot arm means reaching a fuel inlet in a cluttered workspace, then making contact without forcing the
structure being entered. This repository holds the motion pipeline for that task, built and run in simulation on
ROS 2 Jazzy and Gazebo Harmonic. It is the code of a bachelor's
thesis, built around the KUKA KR6 R700.

## Method

1. **Analytical inverse kinematics.** Paden-Kahan subproblems give exact solutions, up to eight for one pose. A
   selector picks the one that keeps the motion smooth, so the arm does not jump between solution branches.
2. **STOMP.** Gradient-free stochastic optimisation plans smooth, collision-free gross motion.
3. **Bubble strips.** The planned path is pushed away from obstacles while it keeps its overall shape.
4. **Admittance control.** The arm yields to measured contact force during nozzle insertion.

The mission runs in joint space for the large motions and along a straight Cartesian line for insertion and
extraction: rest, dispenser, pre-approach, inlet, and back.

<p align="center">
  <img src="assets/tracking.gif" width="80%" alt="KUKA KR6 R700 arm following a closed Möbius path in RViz">
  <br>
  <sub>A KUKA KR6 R700 tracking a Möbius path with the analytical solver</sub>
</p>

## Results

**Obstacle avoidance.** The planner was run 50 times on a KUKA KR6 R700, each time with two obstacles placed at random
along the path. No run collided. The smallest clearance was 8.2 cm, and the mean of the per-run minimum was 11.9 cm.

<p align="center">
  <img src="assets/clearance.webp" width="80%" alt="Histogram of the minimum clearance in each of the 50 runs">
  <br>
  <sub>Minimum clearance between the arm and the obstacles in each run</sub>
</p>

**Moving obstacles.** A companion study in `obstacle/` compares four reactive methods on a KUKA KR6 R700 over ten
scenarios in an offline kinematic simulation, most of them with an obstacle moving towards the arm.

| Method | Collisions | Smallest separation |
|---|---|---|
| Distance threshold with stop | 8 of 10 | -13.5 cm |
| Artificial potential field with circular fields | 0 of 10 | 15.0 cm |
| NEO velocity damper | 0 of 10 | 5.4 cm |
| High-order control barrier function | 0 of 10 | 15.0 cm |

A negative separation means the obstacle passed into the arm.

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
obstacle/                  companion study of reactive avoidance methods
```

## Installation

Requirements: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, Python 3.12. The mission planner and the comparison
need only Python:

```bash
pip install numpy scipy matplotlib linearSubproblemSltns qpsolvers osqp
```

For Gazebo, build the ROS 2 workspace:

```bash
source /opt/ros/jazzy/setup.bash
cd refueling/kuka_refuel_ws
colcon build --symlink-install
source install/setup.bash
```

## Running

Plan the full mission without ROS, from `refueling/`:

```bash
python3 refuel_mission.py --robot ur20
```

This plans every segment, reports the clearance and the endpoint error, and saves two plots to `output_graphs/`.
The station needs a longer reach than the KR6 R700 has, so this
command plans with a UR20. If a target is out of reach of the chosen arm, the runner stops and
says so. The UR20 uses a numerical inverse-kinematics solver. The analytical one covers the UR5 and the KUKA arms.

Open an arm in Gazebo:

```bash
ros2 launch kuka_kr6_gazebo gas_station.launch.py   # KUKA KR8 at the fuel station
ros2 launch ur5_gazebo ur5_refuel.launch.py         # UR5
```

Run the comparison of reactive methods, from the repository root:

```bash
python3 obstacle/scripts/benchmark.py
```

## Citation

```bibtex
@misc{shetye2026refuelling,
  author = {Shetye, Anurag},
  title  = {Design of Robotic Arm for Autonomous Refueling Systems},
  note   = {Bachelor's thesis},
  year   = {2026}
}
```

## License

MIT, see `LICENSE`. Robot meshes and descriptions under
`refueling/kuka_refuel_ws/src/` come from their respective vendors and ROS packages and keep their own terms.
