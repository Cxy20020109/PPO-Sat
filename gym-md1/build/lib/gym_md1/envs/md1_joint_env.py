import ast
import csv
import os

import gymnasium as gym
import gymnasium.spaces as spaces
import numpy as np


class MD1JointEnv(gym.Env):
    """Joint request routing and LLM deployment environment.

    The agent chooses a target edge server and an LLM for each request class.
    If the selected LLM is not deployed on the selected server, the environment
    tries to deploy it automatically. This keeps the PPO action space compact
    while still modelling deployment state, memory constraints, service quality,
    latency, cost, and load balancing.
    """

    metadata = {"render_modes": []}

    def __init__(self, render_mode=None, num_queue=8, num_llm=10, num_server=3):
        self.render_mode = render_mode
        self.num_queue = int(num_queue)
        self.num_llm = int(num_llm)
        self.num_server = int(num_server)

        self.time_slot = 600
        self.lambda_low = 15
        self.lambda_high = 25
        self.request_cap = float(self.lambda_high)

        self.R_rl_low = 5.0
        self.R_rl_high = 10.0
        self.R_wireless = self.R_rl_high

        self.server_data_mem_cap = np.array([160.0] * self.num_server, dtype=np.float32)
        self.server_llm_mem_cap = np.array([100.0] * self.num_server, dtype=np.float32)
        self.server_workload_cap = np.array([3000.0] * self.num_server, dtype=np.float32)

        self.task_names = [
            "writing",
            "role_play",
            "reasoning",
            "math",
            "coding",
            "extraction",
            "stem",
            "humanities",
        ]
        base_task_info = [
            [0.8, 1.2, 20.0],
            [0.8, 1.0, 22.0],
            [0.6, 0.6, 35.0],
            [0.7, 0.5, 40.0],
            [0.5, 0.4, 32.0],
            [0.3, 0.25, 12.0],
            [0.6, 0.7, 38.0],
            [0.6, 0.8, 28.0],
        ]
        if self.num_queue <= len(base_task_info):
            self.task_info = np.array(base_task_info[: self.num_queue], dtype=np.float32)
            self.task_names = self.task_names[: self.num_queue]
        else:
            extra = [base_task_info[-1] for _ in range(self.num_queue - len(base_task_info))]
            self.task_info = np.array(base_task_info + extra, dtype=np.float32)
            self.task_names = self.task_names + [
                f"task_{i}" for i in range(len(base_task_info), self.num_queue)
            ]

        self.tau_max = self.task_info[:, 0]
        self.task_data_size = self.task_info[:, 1]
        self.task_compute = self.task_info[:, 2]

        self.llm_names = [f"llm_{i}" for i in range(self.num_llm)]
        self.llm_mem_demand = np.zeros(self.num_llm, dtype=np.float32)
        self.llm_speed = np.ones(self.num_llm, dtype=np.float32)
        self.llm_quality = np.zeros((self.num_llm, self.num_queue), dtype=np.float32)
        self.llm_price = np.zeros((self.num_llm, self.num_queue), dtype=np.float32)
        self._load_llm_parameters()

        self.R_ready = np.zeros(self.num_queue, dtype=np.float32)
        self.server_data_mem_available = self.server_data_mem_cap.copy()
        self.server_llm_mem_available = self.server_llm_mem_cap.copy()
        self.server_workload = np.zeros(self.num_server, dtype=np.float32)
        self.L = np.zeros((self.num_server, self.num_llm), dtype=np.float32)

        self.average_count = 0.0
        self.average_delay = 0.0
        self.last_server_choice = np.zeros(self.num_queue, dtype=np.int32)
        self.last_llm_choice = np.zeros(self.num_queue, dtype=np.int32)

        self.obs_dim = (
            self.num_queue
            + 1
            + self.num_server
            + self.num_server
            + self.num_server
            + self.num_server * self.num_llm
            + self.num_llm
            + self.num_llm
            + self.num_llm
            + self.num_llm
        )
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_queue * 2,),
            dtype=np.float32,
        )

        self.state = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.R_ready = self._sample_requests()
        self.R_wireless = float(self.np_random.uniform(self.R_rl_low, self.R_rl_high))

        self.server_data_mem_available = self.server_data_mem_cap.copy()
        self.server_llm_mem_available = self.server_llm_mem_cap.copy()
        self.server_workload[:] = 0.0
        self.L[:, :] = 0.0

        self.average_count = 0.0
        self.average_delay = 0.0
        self.last_server_choice[:] = 0
        self.last_llm_choice[:] = 0

        self.state = self._build_observation()
        return self.state.copy(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != self.num_queue * 2:
            raise ValueError(
                f"Expected action size {self.num_queue * 2}, got {action.size}."
            )

        server_idx, llm_idx = self._decode_action(action)
        self.last_server_choice = server_idx
        self.last_llm_choice = llm_idx

        self.server_workload[:] = 0.0
        data_used = np.zeros(self.num_server, dtype=np.float32)

        total_requests = float(np.sum(self.R_ready))
        if total_requests <= 0:
            total_requests = 1.0

        weighted_delay = 0.0
        weighted_quality = 0.0
        weighted_cost = 0.0
        experience_sum = 0.0
        failed_requests = 0.0
        late_requests = 0.0
        deployment_count = 0.0
        deployment_cost = 0.0
        memory_violation = 0.0

        for task_id in range(self.num_queue):
            req_count = float(self.R_ready[task_id])
            if req_count <= 0:
                continue

            server = int(server_idx[task_id])
            llm = int(llm_idx[task_id])

            if self.L[server, llm] < 0.5:
                mem_need = float(self.llm_mem_demand[llm])
                if self.server_llm_mem_available[server] >= mem_need:
                    self.L[server, llm] = 1.0
                    self.server_llm_mem_available[server] -= mem_need
                    deployment_count += 1.0
                    deployment_cost += self._deployment_cost(llm)
                else:
                    memory_violation += mem_need - float(
                        self.server_llm_mem_available[server]
                    )
                    failed_requests += req_count
                    continue

            data_used[server] += req_count * float(self.task_data_size[task_id])
            workload = req_count * float(self.task_compute[task_id])
            self.server_workload[server] += workload

            delay = self._estimate_delay(task_id, server, llm)
            quality = float(self.llm_quality[llm, task_id])
            price = float(self.llm_price[llm, task_id])
            delay_score = max(0.0, 1.0 - delay / max(float(self.tau_max[task_id]), 1e-6))
            experience = quality * delay_score

            weighted_delay += req_count * delay
            weighted_quality += req_count * quality
            weighted_cost += req_count * price
            experience_sum += req_count * experience

            if delay > float(self.tau_max[task_id]):
                late_requests += req_count

        self.server_data_mem_available = np.maximum(
            self.server_data_mem_cap - data_used, 0.0
        )
        data_memory_violation = float(
            np.sum(np.maximum(data_used - self.server_data_mem_cap, 0.0))
        )
        memory_violation += data_memory_violation

        workload_violation = float(
            np.sum(np.maximum(self.server_workload - self.server_workload_cap, 0.0))
        )
        load_ratio = self.server_workload / np.maximum(self.server_workload_cap, 1e-6)
        load_balance_penalty = float(np.std(load_ratio))

        avg_delay = weighted_delay / total_requests
        avg_quality = weighted_quality / total_requests
        avg_cost = weighted_cost / total_requests
        avg_experience = experience_sum / total_requests
        failed_rate = failed_requests / total_requests
        delay_violation_rate = late_requests / total_requests
        llm_reuse_rate = max(0.0, 1.0 - deployment_count / total_requests)

        reward = (
            10.0 * avg_experience
            - 2.0 * avg_delay
            - 1.0 * avg_cost
            - 5.0 * failed_rate
            - 2.0 * delay_violation_rate
            - 3.0 * self._normalize_memory_violation(memory_violation)
            - 3.0 * self._normalize_workload_violation(workload_violation)
            - 1.0 * load_balance_penalty
            - 0.1 * deployment_cost
        )

        self._update_average_delay(avg_delay)

        self.R_ready = self._sample_requests()
        self.R_wireless = float(self.np_random.uniform(self.R_rl_low, self.R_rl_high))
        self.state = self._build_observation()

        info = {
            "average_delay": self.average_delay,
            "step_delay": avg_delay,
            "average_quality": avg_quality,
            "average_cost": avg_cost,
            "average_user_experience": avg_experience,
            "success_rate": 1.0 - failed_rate,
            "delay_violation_rate": delay_violation_rate,
            "memory_violation": memory_violation,
            "workload_violation": workload_violation,
            "load_balance_penalty": load_balance_penalty,
            "deployment_count": deployment_count,
            "deployment_cost": deployment_cost,
            "llm_reuse_rate": llm_reuse_rate,
        }
        return self.state.copy(), float(reward), False, False, info

    def _load_llm_parameters(self):
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        )
        csv_path = os.path.join(project_root, "dataset", "model_param.csv")

        rows = []
        if os.path.exists(csv_path):
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

        for i in range(self.num_llm):
            if i < len(rows):
                row = rows[i]
                self.llm_names[i] = row.get("model", self.llm_names[i])
                self.llm_mem_demand[i] = self._read_float(row, "memory_fp16_gb", 10.0)
                raw_speed = self._read_float(row, "intermediate_size", 1.0)
                self.llm_speed[i] = max(raw_speed, 1.0)
                quality_vec = self._read_vector(row.get("llm_acc", ""), self.num_queue)
                price_vec = self._read_vector(row.get("llm_price", ""), self.num_queue)
                if quality_vec is None:
                    quality_vec = np.full(self.num_queue, 6.0, dtype=np.float32)
                if price_vec is None:
                    price_vec = self._derive_price_vector(
                        self.llm_mem_demand[i], self.llm_speed[i], quality_vec
                    )
                self.llm_quality[i] = np.clip(quality_vec / 10.0, 0.0, 1.0)
                self.llm_price[i] = np.clip(price_vec, 0.0, None)
            else:
                scale = 1.0 + 0.08 * i
                self.llm_mem_demand[i] = 8.0 * scale
                self.llm_speed[i] = 4096.0 * scale
                quality_vec = np.full(self.num_queue, min(0.95, 0.55 + 0.03 * i))
                self.llm_quality[i] = quality_vec
                self.llm_price[i] = 0.02 + 0.005 * i

        max_speed = float(np.max(self.llm_speed))
        if max_speed > 0:
            self.llm_speed = self.llm_speed / max_speed
        self.llm_speed = np.clip(self.llm_speed, 0.05, 1.0)

        max_price = float(np.max(self.llm_price))
        if max_price > 0:
            self.llm_price = self.llm_price / max_price

    def _build_observation(self):
        obs = np.concatenate(
            [
                np.clip(self.R_ready / self.request_cap, 0.0, 1.0),
                np.array(
                    [
                        (self.R_wireless - self.R_rl_low)
                        / max(self.R_rl_high - self.R_rl_low, 1e-6)
                    ],
                    dtype=np.float32,
                ),
                np.clip(
                    self.server_data_mem_available
                    / np.maximum(self.server_data_mem_cap, 1e-6),
                    0.0,
                    1.0,
                ),
                np.clip(
                    self.server_llm_mem_available
                    / np.maximum(self.server_llm_mem_cap, 1e-6),
                    0.0,
                    1.0,
                ),
                np.clip(
                    self.server_workload / np.maximum(self.server_workload_cap, 1e-6),
                    0.0,
                    1.0,
                ),
                self.L.reshape(-1).astype(np.float32),
                np.clip(
                    self.llm_mem_demand
                    / max(float(np.max(self.llm_mem_demand)), 1e-6),
                    0.0,
                    1.0,
                ),
                np.clip(self.llm_speed, 0.0, 1.0),
                np.clip(np.mean(self.llm_quality, axis=1), 0.0, 1.0),
                np.clip(np.mean(self.llm_price, axis=1), 0.0, 1.0),
            ]
        ).astype(np.float32)
        return obs

    def _sample_requests(self):
        requests = self.np_random.uniform(
            self.lambda_low, self.lambda_high, size=(self.num_queue,)
        )
        return np.round(requests).astype(np.float32)

    def _decode_action(self, action):
        action = np.clip(action, 0.0, 0.999999).reshape(self.num_queue, 2)
        server_idx = np.floor(action[:, 0] * self.num_server).astype(np.int32)
        llm_idx = np.floor(action[:, 1] * self.num_llm).astype(np.int32)
        server_idx = np.clip(server_idx, 0, self.num_server - 1)
        llm_idx = np.clip(llm_idx, 0, self.num_llm - 1)
        return server_idx, llm_idx

    def _estimate_delay(self, task_id, server, llm):
        req_count = float(self.R_ready[task_id])
        task_data = float(self.task_data_size[task_id])
        task_compute = float(self.task_compute[task_id])
        speed = max(float(self.llm_speed[llm]), 0.05)
        load_ratio = float(
            self.server_workload[server] / max(self.server_workload_cap[server], 1e-6)
        )

        transmission_delay = task_data / max(self.R_wireless, 1e-6)
        inference_delay = task_compute / (120.0 * speed)
        queue_delay = 0.15 * max(load_ratio, 0.0) + 0.001 * req_count
        return transmission_delay + inference_delay + queue_delay

    def _deployment_cost(self, llm):
        return float(0.01 * self.llm_mem_demand[llm] + 0.05 * np.mean(self.llm_price[llm]))

    def _normalize_memory_violation(self, violation):
        cap = float(np.sum(self.server_data_mem_cap) + np.sum(self.server_llm_mem_cap))
        return float(violation / max(cap, 1e-6))

    def _normalize_workload_violation(self, violation):
        cap = float(np.sum(self.server_workload_cap))
        return float(violation / max(cap, 1e-6))

    def _update_average_delay(self, delay):
        self.average_count += 1.0
        self.average_delay = (
            (self.average_count - 1.0) / self.average_count
        ) * self.average_delay + delay / self.average_count

    @staticmethod
    def _read_float(row, key, default):
        try:
            value = row.get(key, "")
            if value == "":
                return float(default)
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _read_vector(raw, expected_len):
        if raw is None or str(raw).strip() == "":
            return None
        try:
            values = np.array(ast.literal_eval(str(raw)), dtype=np.float32).reshape(-1)
        except (SyntaxError, ValueError):
            return None
        if values.size == 0:
            return None
        if values.size < expected_len:
            values = np.pad(values, (0, expected_len - values.size), mode="edge")
        return values[:expected_len].astype(np.float32)

    @staticmethod
    def _derive_price_vector(mem_demand, speed, quality_vec):
        quality = np.array(quality_vec, dtype=np.float32) / 10.0
        base = 0.02 + 0.001 * float(mem_demand) + 0.000001 * float(speed)
        return base * (0.8 + 0.4 * quality)
