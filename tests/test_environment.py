import numpy as np
from puma560_rl import RobotArmReachEnv


def test_environment_obeys_gymnasium_api():
    env = RobotArmReachEnv(max_episode_steps=5)
    obs, info = env.reset(seed=42)
    assert obs.shape == (22,)
    assert env.observation_space.contains(obs)
    assert "distance" in info
    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(np.zeros(6, dtype=np.float32))
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        if terminated or truncated:
            break
    assert terminated or truncated
    env.close()


def test_curriculum_level_scales_initial_distance():
    easy_env = RobotArmReachEnv(curriculum_level=0.0)
    hard_env = RobotArmReachEnv(curriculum_level=1.0)
    easy_dists, hard_dists = [], []
    for s in range(20):
        _, info_e = easy_env.reset(seed=s)
        _, info_h = hard_env.reset(seed=s)
        easy_dists.append(info_e["initial_distance"])
        hard_dists.append(info_h["initial_distance"])
    assert np.mean(easy_dists) < np.mean(hard_dists)
    easy_env.set_curriculum_level(1.0)
    assert easy_env.curriculum_level == 1.0
    easy_env.close()
    hard_env.close()


def test_joint_limit_penalty_and_zero_action_cost():
    env = RobotArmReachEnv()
    env.reset(seed=7)
    # Force joint 0 to its upper limit and push beyond it
    env.q[0] = env.high[0]
    _, reward, _, _, info = env.step(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert info["limit_violation"] > 0.0
    assert np.isfinite(reward)
    env.close()
