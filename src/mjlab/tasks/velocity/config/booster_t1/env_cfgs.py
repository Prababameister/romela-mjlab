""" Booster T1 task config for velocity tracking.

    uv run list-envs
    uv run play Mjlab-Standing-Flat-Booster-T1 --agent zero
    uv run play Mjlab-Standing-Flat-Booster-T1 --agent random

all work, so you can visually sanity-check the robot loads, stands in a
sane pose, and the leg joints respond to actions -- before we add
velocity commands, a real reward function, and RSL-RL training on top.
"""
import math

from mjlab.asset_zoo.robots.booster_t1.t1_constants import (
  FOOT_BODY_NAMES,
  FOOT_GEOM_NAMES,
  ILLEGAL_CONTACT_BODY_NAMES,
  LEG_JOINT_NAMES,
  ARM_HEAD_WAIST_JOINT_NAMES,
  get_t1_robot_cfg,
)

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from mjlab.asset_zoo.robots.booster_t1.t1_constants import get_t1_robot_cfg

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp

from mjlab.managers import (
    CommandTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    ActionTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)

from mjlab.managers.action_manager import ActionTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from mjlab.utils.noise import GaussianNoiseCfg

from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab.envs.mdp import events as event_fns, dr
from src.mjlab.sensor import TerrainHeightData, TerrainHeightSensorCfg

from mjlab.sensor import (
  GridPatternCfg,
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)

from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

def booster_t1_velocity_env_cfg(num_envs: int = 4096, play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create base task for Booster T1"""

  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70

  cfg.scene.entities = {"robot": get_t1_robot_cfg()}

  robot_cfg = SceneEntityCfg("robot")
  leg_joints_cfg = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)
  trunk_cfg = SceneEntityCfg("robot", body_names=["Trunk"])

  cfg.scene.terrain.terrain_type = "plane"

  ##
  # Sensors
  ##

  # Set raycast sensor frame to T1 Waist
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = "Waist"

  # Wire foot height scans to per-foot sites
  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot_collision" for side in ("left", "right")
  )

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in site_names
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)

  feet_contact_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
        mode="subtree",
        pattern=r"^(left_foot_link|right_foot_link)$",
        entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="Waist", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="Waist", entity="robot"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_contact_cfg,
    self_collision_cfg,
  )

  ##
  # Observations
  ##

  # Observation Order
  # 1. projected_gravity (3)
  # 2. base angular velocity (3)
  # 3. velocity commands (3)
  # 4. sin and cos gait phase (2)
  # 6. rel_joint_pos = dof_pose - dof_default_pose (12)
  # 7. dof_vel (12)
  # 8. previous actions (12)

  actor_terms = {
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=GaussianNoiseCfg(mean=0.0, std=0.01)
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.base_ang_vel,
      params={"asset_cfg": robot_cfg}

    ),
    "commands": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"}
    ),
    "gait_clock": ObservationTermCfg(
      func=mdp.gait_clock,
      params={
        "command_name": "twist",
        "command_threshold": 0.05,
        "gait_frequency": 1.25
      }
    ),
    "rel_joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"asset_cfg": leg_joints_cfg},
      noise=GaussianNoiseCfg(mean=0.0, std=0.01)
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      params={"asset_cfg": leg_joints_cfg},
      noise=GaussianNoiseCfg(mean=0.0, std=0.1)
    ),
    "last_action": ObservationTermCfg(
      func=mdp.last_action,
      params={
        "action_name": "joint_pos"
      }
    )
  }

  # Critic Order
  # 1. **actor_terms (47)
  # 2. Base mass + CoM offsets (4)
  # 3. Base linear velocity (3)
  # 4. Base height above terrain (1)
  # 5. Applied Force on trunk x 0.1 (3)
  # 6. Applied push torque on trunk x 0.5 (3)

  critic_terms = {
    **actor_terms,
    "base_mass_scaled": ObservationTermCfg(
      func=mdp.com_body_mass,
    ),
    "base_com_offset": ObservationTermCfg(
      func=mdp.com_body_offset,
    ),
    "base_lin_vel": ObservationTermCfg(
      func=mdp.base_lin_vel,
    ),
    "base_height": ObservationTermCfg(
      func=envs_mdp.height_scan,
      params={"sensor_name": "terrain_scan"},
      scale=1,
    ),
    "applied_push_force": ObservationTermCfg(
      func=mdp.base_push_force_priv,
      params={"asset_cfg": trunk_cfg},
      scale=0.1,
    ),
    "applied_push_torque": ObservationTermCfg(
      func=mdp.base_push_torque_priv,
      params={"asset_cfg": trunk_cfg},
      scale=0.5,
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    )
  }

  cfg.observations = observations

  ##
  # Actions
  ##

  # joint_pos_action = cfg.actions["joint_pos"]
  # assert isinstance(joint_pos_action, JointPositionActionCfg)
  # joint_pos_action.scale = T1_ACTION_SCALE

  ##
  # Events
  ##

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("Trunk",)

  ##
  # Rewards
  ##

  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    # Lower body.
    r".*Hip_Pitch.*": 0.3,
    r".*Hip_Roll.*": 0.15,
    r".*Hip_Yaw.*": 0.15,
    r".*Knee_Pitch.*": 0.35,
    r".*Ankle_Pitch.*": 0.25,
    r".*Ankle_Roll.*": 0.1,
    # Waist.
    r"Waist": 0.2,
    # Arms.
    r".*Shoulder_Pitch.*": 0.15,
    r".*Shoulder_Roll.*": 0.15,
    r".*Elbow_Pitch.*": 0.15,
    r".*Elbow_Yaw.*": 0.15,
    r".*Head.*": 0.05
  }
  cfg.rewards["pose"].params["std_running"] = {
    # Lower body.
    r".*Hip_Pitch.*": 0.5,
    r".*Hip_Roll.*": 0.2,
    r".*Hip_Yaw.*": 0.2,
    r".*Knee_Pitch.*": 0.6,
    r".*Ankle_Pitch.*": 0.35,
    r".*Ankle_Roll.*": 0.15,
    # Waist.
    r"Waist": 0.3,
    # Arms.
    r".*Shoulder_Pitch.*": 0.5,
    r".*Shoulder_Roll.*": 0.2,
    r".*Elbow_Pitch.*": 0.35,
    r".*Elbow_Yaw.*": 0.35,
    r".*Head.*": 0.05
  }

  cfg.rewards["upright"].params["asset_cfg"].body_names = ("Trunk",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("Trunk",)

  cfg.rewards["body_ang_vel"].weight = -0.08
  cfg.rewards["angular_momentum"].weight = -0.03

  for reward_name in ["foot_clearance", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.02
  cfg.rewards["air_time"].weight = 0.0

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  cfg.rewards["alternating_feet"] = RewardTermCfg(
    func=mdp.alternating_feet_contact,
    weight=0.5,
    params={
      "sensor_name": feet_contact_cfg.name,
      "command_name": "twist",
      "command_threshold": 0.1,
      "gait_frequency": 1.25,  # Match imitation data frequency
    },
  )

  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum.pop("terrain_levels", None)

  cfg.viewer.body_name = "Trunk"

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    twist_cmd = cfg.commands["twist"]

    twist_cmd.ranges.lin_vel_x = (-1.5, 2.0)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}

  return cfg

def booster_t1_velocity_play_env_cfg() -> ManagerBasedRlEnvCfg:
  """Play/eval variant: fewer envs, longer episode, no randomization."""
  cfg = booster_t1_velocity_env_cfg(num_envs=1, play=True)
  return cfg
