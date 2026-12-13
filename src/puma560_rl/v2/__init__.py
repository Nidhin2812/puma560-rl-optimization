"""Version 2: Full 6-DOF torque-controlled PUMA-560 simulation with actuator dynamics."""

from .collision import CollisionChecker, SphereObstacle
from .config import load_v2_config
from .dynamics import ActuatorDynamics, JointDynamicsParams
from .environment import RobotArmV2Env
from .kinematics import PUMA560KinematicsV2
from .reward import RewardWeights, compute_v2_reward

__all__ = [
    "PUMA560KinematicsV2",
    "JointDynamicsParams",
    "ActuatorDynamics",
    "SphereObstacle",
    "CollisionChecker",
    "RewardWeights",
    "compute_v2_reward",
    "RobotArmV2Env",
    "load_v2_config",
]
