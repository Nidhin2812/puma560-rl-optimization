import numpy as np
from puma560_rl import PUMA560Kinematics


def test_forward_kinematics_is_valid_transform():
    robot = PUMA560Kinematics()
    transform = robot.forward_kinematics(np.zeros(6))
    assert transform.shape == (4, 4)
    assert np.allclose(transform[3], [0, 0, 0, 1])
    rotation = transform[:3, :3]
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
    assert np.isclose(np.linalg.det(rotation), 1.0, atol=1e-7)


def test_joint_positions_contains_base_and_six_links():
    points = PUMA560Kinematics().joint_positions(np.zeros(6))
    assert points.shape == (7, 3)
    assert np.allclose(points[0], np.zeros(3))


def test_inverse_kinematics_reaches_fk_target():
    robot = PUMA560Kinematics()
    q = np.deg2rad([20, -35, 40, 15, 25, -10])
    target = robot.forward_kinematics(q)[:3, 3]
    solution, error, _ = robot.inverse_kinematics(target, initial_guess=q + 0.02)
    assert solution.shape == (6,)
    assert error < 1e-3
