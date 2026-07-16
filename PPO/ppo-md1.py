import os
import random
import time
from dataclasses import dataclass
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter
import gym_md1

@dataclass
# 配置类，用来保存训练参数
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    """实验名称"""
    seed: int = 1
    """seed of the experiment"""
    """整个实验的种子设置"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    """设置cuda的随机数种子"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    """是否默认使用cuda"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    """开启W&B，暂时不开启，因为没有注册账号"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    """上传到W&B的项目的名称"""
    wandb_entity: Optional[str] = None
    """the entity (team) of wandb's project"""
    """W&B团队名称"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    """是否捕获视频，不需要，因为没有视频"""
    save_model: bool = True
    """whether to save model into the `runs/{run_name}` folder"""
    """是否存储模型"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    """是否上传到hugging face"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""
    """上传到hugging face使用的名称"""

    # Algorithm specific arguments
    # 具体使用的环境ID
    env_id: str = 'gym_md1/MD1Model-v0'
    trace_path: str = ""
    """normalized Alibaba trace workload CSV; empty means random workload"""
    trace_loop: bool = True
    """whether to loop trace replay after reaching the last slot"""
    trace_random_start: bool = True
    """whether each episode starts from a random trace slot"""
    trace_request_scale: float = 1.0
    """multiply trace request counts before feeding the environment"""
    delay_log_path: str = ""
    """CSV path for MD1JointEnv delay component records; empty disables logging"""
    # 总训练步数
    total_timesteps: int = 300000
    # Adam 优化器学习率
    learning_rate: float = 3e-4
    # 并行环境数量
    num_envs: int = 1
    # 每个环境每次采样的步数
    num_steps: int = 2048
    # 学习衰减率
    anneal_lr: bool = True
    # 折扣因子
    gamma: float = 0.99
    # GAE的系数
    gae_lambda: float = 0.95
    # PPO算法的超参数
    num_minibatches: int = 32
    update_epochs: int = 10
    # 优势函数正则化
    norm_adv: bool = True
    # 剪裁clip系数
    clip_coef: float = 0.2
    # 剪裁价值函数
    clip_vloss: bool = True
    # 熵奖励系数。越大越鼓励搜索
    ent_coef: float = 0.5
    # 价值函数损失权重
    vf_coef: float = 0.5
    # 梯度裁剪阈值，防止梯度爆炸。
    max_grad_norm: float = 0.5
    # 目标KL散度阈值
    target_kl: Optional[float] = None

    # 运行时参数
    batch_size: int = 0
    minibatch_size: int = 0
    # 迭代轮次
    num_iterations: int = 0

# 创建环境
def make_env(
    env_id,
    idx,
    capture_video,
    run_name,
    gamma,
    trace_path="",
    trace_loop=True,
    trace_random_start=True,
    trace_request_scale=1.0,
    delay_log_path="",
):
    def thunk():
        env_kwargs = {}
        if trace_path:
            env_kwargs = {
                "trace_path": trace_path,
                "trace_loop": trace_loop,
                "trace_random_start": trace_random_start,
                "trace_request_scale": trace_request_scale,
            }
        if delay_log_path:
            env_kwargs["delay_log_path"] = delay_log_path
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array", **env_kwargs)
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id, **env_kwargs)
        env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env

    return thunk


TASK_METRIC_KEYS = [
    "average_delay",
    "step_delay",
    "average_quality",
    "average_cost",
    "average_satisfaction",
    "average_delay_score",
    "average_user_experience",
    "success_rate",
    "delay_violation_rate",
    "memory_violation",
    "workload_violation",
    "load_balance_penalty",
    "deployment_count",
    "eviction_count",
    "deployment_cost",
    "llm_reuse_rate",
]


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """初始化神经网络参数"""
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

# PPO算法的神经网络模型，包含一个critic网络和一个actor网络
class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        # 价值网络：输入是环境的状态，输出是一个值函数的估计，表示当前状态未来能获得的奖励
        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),  # prod各个元素相乘
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        # 策略网络：输入环境状态，输出动作分布的均值
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, np.prod(envs.single_action_space.shape)), std=0.01),
        )
        # 从这个分布中采样动作，输出动作分布的标准差，初始值为0
        self.actor_logstd = nn.Parameter(torch.zeros(1, np.prod(envs.single_action_space.shape)))

    # 估计状态价值
    def get_value(self, x):
        return self.critic(x)

    # 返回 动作、动作的log概率、动作分布的熵、状态价值
    def get_action_and_value(self, x, action=None):
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)


if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps) # 2048
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size #迭代轮次
    env_name = args.env_id.split("/")[-1]
    start_time = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    run_name = f"{env_name}__{start_time}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # 固定随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # 构造并行环境
    envs = gym.vector.SyncVectorEnv(
        [
            make_env(
                args.env_id,
                i,
                args.capture_video,
                run_name,
                args.gamma,
                args.trace_path,
                args.trace_loop,
                args.trace_random_start,
                args.trace_request_scale,
                args.delay_log_path,
            )
            for i in range(args.num_envs)
        ]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    # 创建模型和优化器
    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # 训练缓存区，每一步的状态、动作、动作对应的旧策略log概率、奖励、终止标志、价值网络的输出
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # 环境reset，全局步数、记录训练开始时间、重置所有环境、把环境转成Tensor、结束标志设置成0
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        #采样循环，每次采样2048步，收集状态、动作、奖励等数据
        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # 用当前策略采样动作
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            if "final_info" in infos:
                # 任务特定指标
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                        writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                        writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                    for metric_key in TASK_METRIC_KEYS:
                        if info and metric_key in info:
                            writer.add_scalar(f"charts/{metric_key}", info[metric_key], global_step)
                    if info and "average_delay" in info:
                        print(f"global_step={global_step}, average_delay={info['average_delay']}")
                print(f'action = {action}')


        # GAE优势估计
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            # PPO回报指标
            returns = advantages + values

        # 展平 batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # 策略网络和价值网络的更新
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                # 计算概率比率，PPO的核心思想是限制新旧策略之间的变化，防止更新过大导致性能下降
                ratio = logratio.exp()

                # KL相关计算
                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                # 优势正则化
                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # 策略损失，1为未裁剪的损失，2为裁剪后的损失，取两者的最大值作为最终的策略损失
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # 价值损失
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                # 总损失 = 策略损失 - 熵损失 + 价值损失，熵损失鼓励策略的探索，价值损失确保价值网络的准确性
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
                
                # 反向传播与参数更新
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        # 解释方差，衡量价值网络的预测能力，值越接近1表示预测越好，值为0表示没有解释能力，负值表示预测比简单的平均值更差
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # 记录训练指标
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        writer.add_scalar("losses/loss", loss.item(), global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    # 模型保存与评估
    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(agent.state_dict(), model_path)
        print(f"model saved to {model_path}")
        from cleanrl_utils.evals.ppo_eval import evaluate

        # 调用评估函数
        episodic_returns, episodic_metrics = evaluate(
            model_path,
            make_env,
            args.env_id,
            eval_episodes=10,
            run_name=f"{run_name}-eval",
            Model=Agent,
            device=device,
            capture_video=False,
            gamma=args.gamma,
            trace_path=args.trace_path,
            trace_loop=args.trace_loop,
            trace_random_start=False,
            trace_request_scale=args.trace_request_scale,
            delay_log_path=args.delay_log_path,
            eval_output_dir=f"runs/{run_name}",
        )
        for idx, episodic_return in enumerate(episodic_returns):
            writer.add_scalar("eval/episodic_return", episodic_return, idx)
        for metric_key, metric_values in episodic_metrics.items():
            for idx, metric_value in enumerate(metric_values):
                writer.add_scalar(f"eval/{metric_key}", metric_value, idx)

        if args.upload_model:
            from cleanrl_utils.huggingface import push_to_hub

            repo_name = f"{args.env_id}-{args.exp_name}-seed{args.seed}"
            repo_id = f"{args.hf_entity}/{repo_name}" if args.hf_entity else repo_name
            push_to_hub(args, episodic_returns, repo_id, "PPO", f"runs/{run_name}", f"videos/{run_name}-eval")

    envs.close()
    writer.close()
