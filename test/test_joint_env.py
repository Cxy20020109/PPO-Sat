import gymnasium as gym
import gym_md1


def test_env_rollout(steps: int = 5, num_llm: int = 10) -> None:
    """简单 rollout 测试：随机与 MD1Joint 环境交互若干步。"""

    env = gym.make("gym_md1/MD1Joint-v0", num_llm=num_llm)

    obs, info = env.reset()
    print("Initial obs shape:", obs.shape)
    print("Initial obs:", obs)

    for i in range(steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {i}: reward={reward}, terminated={terminated}, truncated={truncated}, info={info}")

        if terminated or truncated:
            obs, info = env.reset()
            print("Environment reset.")

    env.close()


def test_llm_params(num_llm: int = 10) -> None:
    """打印 MD1Joint 环境中加载的 LLM 参数，用于检查数据集映射是否正确。"""

    env = gym.make("gym_md1/MD1Joint-v0", num_llm=num_llm)
    env_unwrapped = env.unwrapped

    print("LLM names:", getattr(env_unwrapped, "llm_names", None))
    print("hidden_size (model_dim):", env_unwrapped.llm_model_dim)
    print("memory_fp16_gb (mem_demand):", env_unwrapped.llm_mem_demand)
    print("token_rate (intermediate_size):", env_unwrapped.llm_token_rate)
    print("llm_acc shape:", env_unwrapped.llm_acc.shape)
    print("llm_acc[0]:", env_unwrapped.llm_acc[0])

    env.close()


if __name__ == "__main__":
    # 默认先打印一次 LLM 参数，再做一次 rollout 测试
    test_llm_params()
    test_env_rollout()
