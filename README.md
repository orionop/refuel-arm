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

## Repository layout

```
refueling/
├── refuel_mission.py      mission runner
├── stomp_collision.py     trajectory optimisation
├── bubble_strips.py       reactive path deformation
├── admittance_*.py        force-compliant insertion
├── car_model.py           fuel inlet target and markers
└── kuka_refuel_ws/src/    ROS 2 packages: robot descriptions, worlds, launch files
```

## Installation

Requirements: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, Python 3.12. The mission planner needs only
Python:

```bash
pip install numpy scipy matplotlib linearSubproblemSltns
```

For the ROS 2 launch files, build the workspace:

```bash
source /opt/ros/jazzy/setup.bash
cd refueling/kuka_refuel_ws
colcon build --symlink-install
source install/setup.bash
```

## Running

Plan the full mission without ROS or Gazebo, from `refueling/`:

```bash
python3 refuel_mission.py --robot kr8
```

This plans every segment for a KUKA KR8 R2100, whose reach covers the whole station, and saves two plots to
`output_graphs/`. It reports the clearance of each segment, plans again if a path is not clear, and stops if none is.

Run the mission in Gazebo, which needs no ROS. Start the station in one terminal, from `refueling/`:

```bash
cd kuka_refuel_ws/src/kuka_kr6_gazebo
GZ_SIM_RESOURCE_PATH=$PWD/models gz sim -r worlds/refuel_gas_station_demo.sdf
```

And the mission in another, from `refueling/`:

```bash
python3 refuel_mission.py --robot kr8 --gazebo
```

On macOS, start the server with `gz sim -s -r` and the window with `gz sim -g`. The car model is downloaded on the
first start.

Open the KR6 R700 or the UR5 with ROS 2 controllers:

```bash
ros2 launch kuka_kr6_gazebo gazebo.launch.py    # KUKA KR6 R700
ros2 launch ur5_gazebo ur5_refuel.launch.py     # UR5
```

### Using your own arm

1. Add the joint axes, link offsets and joint limits of the arm to `ik_geometric.py`, in the form of `KIN_KR8_R2100`,
   and a branch for it in `IK_solve`. The analytical solver covers arms with a spherical wrist and two parallel axes,
   such as the KUKA arms, and the UR5. Other arms can use the numerical solver, as the UR20 entry does.
2. Add an entry to `STATIONS` in `refuel_mission.py`: the inlet and dispenser positions, the direction in which the
   nozzle enters, the obstacles and the rest pose. `--target X Y Z` and `--dispenser X Y Z` override the positions.
3. To drive the arm, set its joint topics in `send_trajectory_gazebo`, or its controller and joint names in
   `ROS_CONFIG` for `--ros`.

`admittance_controller.py` holds the insertion controller and does not depend on the arm. It takes the measured force
and returns the position offset. `admittance_node.py` runs it on a UR5 with a force sensor.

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
