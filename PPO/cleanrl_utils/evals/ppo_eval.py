import csv
import os
from typing import Callable

import gymnasium as gym
import numpy as np
import torch


EVAL_METRIC_KEYS = [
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


def _first_scalar(value):
    if value is None:
        return None
    array = np.asarray(value)
    if array.size == 0:
        return None
    try:
        return float(array.reshape(-1)[0])
    except (TypeError, ValueError):
        return None


def _first_item(value):
    if value is None:
        return None
    array = np.asarray(value, dtype=object)
    if array.size == 0:
        return None
    return array.reshape(-1)[0]


def _append_decision_rows(decision_rows, records, episode_index, step_index):
    if not records:
        return
    for record in records:
        row = {
            "eval_episode": episode_index,
            "eval_step": step_index,
        }
        row.update(record)
        decision_rows.append(row)


def _append_deployment_rows(deployment_rows, matrix, episode_index, step_index):
    if matrix is None:
        return
    matrix = np.asarray(matrix)
    if matrix.ndim != 2:
        return
    for server in range(matrix.shape[0]):
        for llm in range(matrix.shape[1]):
            deployment_rows.append(
                {
                    "eval_episode": episode_index,
                    "eval_step": step_index,
                    "server": server,
                    "llm": llm,
                    "deployed": int(matrix[server, llm] > 0),
                }
            )


def _write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(
    model_path: str,
    make_env: Callable,
    env_id: str,
    eval_episodes: int,
    run_name: str,
    Model: torch.nn.Module,
    device: torch.device = torch.device("cpu"),
    capture_video: bool = True,
    gamma: float = 0.99,
    trace_path: str = "",
    trace_loop: bool = True,
    trace_random_start: bool = False,
    trace_request_scale: float = 1.0,
    delay_log_path: str = "",
    eval_output_dir: str = "",
):
    envs = gym.vector.SyncVectorEnv(
        [
            make_env(
                env_id,
                0,
                capture_video,
                run_name,
                gamma,
                trace_path,
                trace_loop,
                trace_random_start,
                trace_request_scale,
                delay_log_path,
            )
        ]
    )
    agent = Model(envs).to(device)
    agent.load_state_dict(torch.load(model_path, map_location=device))
    agent.eval()

    obs, _ = envs.reset()
    episodic_returns = []
    episodic_metrics = {key: [] for key in EVAL_METRIC_KEYS}
    current_metrics = {key: [] for key in EVAL_METRIC_KEYS}
    decision_rows = []
    deployment_rows = []
    episode_index = 0
    episode_step = 0

    while len(episodic_returns) < eval_episodes:
        actions, _, _, _ = agent.get_action_and_value(torch.Tensor(obs).to(device))
        next_obs, _, _, _, infos = envs.step(actions.cpu().numpy())

        for key in EVAL_METRIC_KEYS:
            scalar = _first_scalar(infos.get(key))
            if scalar is not None:
                current_metrics[key].append(scalar)

        _append_decision_rows(
            decision_rows,
            _first_item(infos.get("decision_records")),
            episode_index,
            episode_step,
        )
        _append_deployment_rows(
            deployment_rows,
            _first_item(infos.get("deployment_matrix")),
            episode_index,
            episode_step,
        )
        episode_step += 1

        if "final_info" in infos:
            for info in infos["final_info"]:
                if "episode" not in info:
                    continue
                print(f"eval_episode={len(episodic_returns)}, episodic_return={info['episode']['r']}")
                episodic_returns += [info["episode"]["r"]]
                for key in EVAL_METRIC_KEYS:
                    if key == "average_delay" and key in info:
                        episodic_metrics[key].append(float(info[key]))
                    elif current_metrics[key]:
                        episodic_metrics[key].append(float(np.mean(current_metrics[key])))
                    elif key in info:
                        episodic_metrics[key].append(float(info[key]))
                    current_metrics[key] = []
                episode_index += 1
                episode_step = 0
        obs = next_obs

    if eval_output_dir:
        _write_csv(os.path.join(eval_output_dir, "eval_offloading_paths.csv"), decision_rows)
        _write_csv(os.path.join(eval_output_dir, "eval_deployment_strategy.csv"), deployment_rows)

    return episodic_returns, episodic_metrics


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download

    from cleanrl.ppo_continuous_action import Agent, make_env

    model_path = hf_hub_download(
        repo_id="sdpkjc/Hopper-v4-ppo_continuous_action-seed1", filename="ppo_continuous_action.cleanrl_model"
    )
    evaluate(
        model_path,
        make_env,
        "Hopper-v4",
        eval_episodes=10,
        run_name=f"eval",
        Model=Agent,
        device="cpu",
        capture_video=False,
    )
