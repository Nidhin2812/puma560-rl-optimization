"""Small inverse-kinematics demonstration using a reachable FK target."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from puma560_rl import PUMA560Kinematics

robot = PUMA560Kinematics()
known_q = np.deg2rad([20, -35, 40, 15, 25, -10])
target = robot.forward_kinematics(known_q)[:3, 3]
solution, error, success = robot.inverse_kinematics(target)
print("Target position (m):", np.round(target, 4))
print("IK solution (deg):", np.round(np.rad2deg(solution), 2))
print(f"Position error: {error:.6f} m | Solver success: {success}")
