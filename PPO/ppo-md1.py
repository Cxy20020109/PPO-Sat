import os
import random
import time
from dataclasses import dataclass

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
    wandb_entity: str = None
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
    env_id: str = 'gym_md1/MD1Model-v0'
    """the id of the environment"""
    """使用的env的id"""
    total_timesteps: int = 300000
    """total timesteps of the experiments"""
    """整个实验一共要跑多少轮"""
    learning_rate: float = 3e-4
    """the learning rate of the optimizer"""
    """学习率，初始3e-4，在adam中使用了学习率衰减"""
    num_envs: int = 1
    """the number of parallel game environments"""
    """构造的矢量环境的个数"""
    num_steps: int = 2048
    """the number of steps to run in each environment per policy rollout"""
    """每次policy rollout需要收集多少数据(跑多少步)"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    """学习率衰减"""
    gamma: float = 0.99
    """the discount factor gamma"""
    """γ"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    """GAE的系数"""
    num_minibatches: int = 32
    """the number of mini-batches"""
    """使用多少个mini batch数"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    """多少轮更新一次策略"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    """优势是否正则化"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    """clip系数"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    """对于 value function进行裁剪"""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    """熵系数"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    """value function系数"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    """梯度裁剪的最大范数"""
    target_kl: float = None
    """the target KL divergence threshold"""
    """目标KL散度阈值"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    """2048"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    """64"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""
    """1M / 2048 = 488"""


def make_env(env_id, idx, capture_video, run_name, gamma):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env

    return thunk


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
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}" #运行名称，包含环境id、实验名称、种子和当前时间戳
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
        [make_env(args.env_id, i, args.capture_video, run_name, args.gamma) for i in range(args.num_envs)]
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
                    if info and "average_delay" in info:
                        print(f"global_step={global_step}, average_delay={info['average_delay']}")
                        writer.add_scalar("charts/average_delay", info['average_delay'], global_step)
                    if info and "average_energy_cons" in info:
                        print(f"global_step={global_step}, average_energy_cons={info['average_energy_cons']}")
                        writer.add_scalar("charts/average_energy_cons", info['average_energy_cons'], global_step)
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
        episodic_returns = evaluate(
            model_path,
            make_env,
            args.env_id,
            eval_episodes=10,
            run_name=f"{run_name}-eval",
            Model=Agent,
            device=device,
            capture_video=False,
            gamma=args.gamma,
        )
        for idx, episodic_return in enumerate(episodic_returns):
            writer.add_scalar("eval/episodic_return", episodic_return, idx)

        if args.upload_model:
            from cleanrl_utils.huggingface import push_to_hub

            repo_name = f"{args.env_id}-{args.exp_name}-seed{args.seed}"
            repo_id = f"{args.hf_entity}/{repo_name}" if args.hf_entity else repo_name
            push_to_hub(args, episodic_returns, repo_id, "PPO", f"runs/{run_name}", f"videos/{run_name}-eval")

    envs.close()
    writer.close()
