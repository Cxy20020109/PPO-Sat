import ast
import csv
import os

# 强化学习环境依赖
import gymnasium as gym
import gymnasium.spaces as spaces
import numpy as np


class MD1JointEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self, render_mode=None, num_queue=8, num_llm=10, num_server=3):
        self.render_mode = render_mode
        self.num_queue = int(num_queue)
        self.num_llm = int(num_llm)
        self.num_server = int(num_server)

        self.time_slot = 600 #请求时间片
        self.lambda_low = 15 #请求到达率下限
        self.lambda_high = 25 #请求到达率上限
        self.request_cap = float(self.lambda_high) #用于归一化

        #无线传输subsystem的传输速率范围，单位为Mbps，用于计算传输时延
        self.R_rl_low = 5.0
        self.R_rl_high = 10.0
        self.R_wireless = self.R_rl_high
        self.server_link_factor = np.linspace(
            0.75, 1.25, self.num_server, dtype=np.float32
        )
        self.server_transmission_rate = np.zeros(self.num_server, dtype=np.float32)

        # 服务器的内存容量和工作负载容量，每台服务器有160GB数据内存容量，
        # 100GB LLM内存容量，120000个token的工作负载容量
        self.server_data_mem_cap = np.array([160.0] * self.num_server, dtype=np.float32)
        self.server_llm_mem_cap = np.array([100.0] * self.num_server, dtype=np.float32)
        self.server_workload_cap = np.array([120000.0] * self.num_server, dtype=np.float32)
        self.server_peak_compute = np.array([2.5e11] * self.num_server, dtype=np.float32)
        self.server_mem_bandwidth = np.array([9.0e10] * self.num_server, dtype=np.float32)
        self.workload_decay = 0.25 #历史负载衰减系数，每个新时隙开始的时候负载保留25%
        self.time_index = 0

        self.n_max = 4096.0
        self.alpha1 = 24.0
        self.alpha2 = 4.0
        self.beta1 = 4.0
        self.beta2 = 2.0
        self.beta3 = 4.0
        self.memory_access_lambda = 2.0
        self.attention_bytes = 2.0
        self.llm_max_concurrency = 8.0
        self.queue_safety_cap = 0.95

        # 用户请求类型定义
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
        # 每种请求类型的参数定义，包括最大时延、数据大小、输入token数和输出token数
        base_task_info = [
            [1.2, 1.2, 700.0, 500.0],
            [1.5, 1.0, 900.0, 700.0],
            [1.0, 0.6, 1200.0, 400.0],
            [0.9, 0.5, 700.0, 300.0],
            [1.4, 0.4, 1400.0, 800.0],
            [0.5, 0.25, 600.0, 120.0],
            [1.1, 0.7, 1100.0, 350.0],
            [1.2, 0.8, 900.0, 500.0],
        ]
        # ？？？？？
        if self.num_queue <= len(base_task_info):
            self.task_info = np.array(base_task_info[: self.num_queue], dtype=np.float32)
            self.task_names = self.task_names[: self.num_queue]
        else:
            extra = [base_task_info[-1] for _ in range(self.num_queue - len(base_task_info))]
            self.task_info = np.array(base_task_info + extra, dtype=np.float32)
            self.task_names = self.task_names + [
                f"task_{i}" for i in range(len(base_task_info), self.num_queue)
            ]
        # 分别取出最大时延、数据大小、输入输出token数和总token需求，方便后续使用
        self.base_tau_max = self.task_info[:, 0].copy()
        self.base_task_data_size = self.task_info[:, 1].copy()
        self.base_task_input_tokens = self.task_info[:, 2].copy()
        self.base_task_output_tokens = self.task_info[:, 3].copy()
        self.tau_max = self.base_tau_max.copy()
        self.task_data_size = self.base_task_data_size.copy()
        self.task_input_tokens = self.base_task_input_tokens.copy()
        self.task_output_tokens = self.base_task_output_tokens.copy()
        self.task_token_demand = self.task_input_tokens + self.task_output_tokens
        self.data_size_jitter = 0.35
        self.input_token_jitter = 0.40
        self.output_token_jitter = 0.45
        self.tolerance_jitter = 0.25

        # 这里定义LLM参数，包括内存需求、处理速度、质量和价格等
        self.llm_names = [f"llm_{i}" for i in range(self.num_llm)]
        self.llm_mem_demand = np.zeros(self.num_llm, dtype=np.float32)
        self.llm_speed = np.ones(self.num_llm, dtype=np.float32)
        self.llm_quality = np.zeros((self.num_llm, self.num_queue), dtype=np.float32)
        self.llm_price = np.zeros((self.num_llm, self.num_queue), dtype=np.float32)
        self.llm_hidden_size = np.full(self.num_llm, 4096.0, dtype=np.float32)
        self.llm_num_layers = np.full(self.num_llm, 32.0, dtype=np.float32)
        self.llm_num_attention_heads = np.full(self.num_llm, 32.0, dtype=np.float32)
        self.llm_vocab_size = np.full(self.num_llm, 32000.0, dtype=np.float32)
        self._load_llm_parameters()

        # 动态状态变量的初始化，包括每种请求的数量、无线传输速率、服务器资源可用情况、服务器负载和LLM部署状态等
        self.R_ready = np.zeros(self.num_queue, dtype=np.float32)
        self.server_data_mem_available = self.server_data_mem_cap.copy()
        self.server_llm_mem_available = self.server_llm_mem_cap.copy()
        self.server_workload = np.zeros(self.num_server, dtype=np.float32)
        self.L = np.zeros((self.num_server, self.num_llm), dtype=np.float32)
        self.llm_last_used = np.zeros((self.num_server, self.num_llm), dtype=np.float32)

        self.average_count = 0.0
        self.average_delay = 0.0
        self.last_server_choice = np.zeros(self.num_queue, dtype=np.int32)
        self.last_llm_choice = np.zeros(self.num_queue, dtype=np.int32)

        # 状态空间定义：包括每种请求的数量、无线传输速率、服务器资源可用情况、服务器负载、
        # LLM部署状态和LLM参数等
        self.obs_dim = (
            self.num_queue
            + 1
            + self.num_server
            + self.num_queue
            + self.num_queue
            + self.num_queue
            + self.num_queue
            + self.num_server
            + self.num_server
            + self.num_server
            + self.num_server * self.num_llm
            + self.num_llm
            + self.num_llm
            + self.num_llm
            + self.num_llm
        )
        # PPO能看到的状态空间
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )
        # PPO能看到的动作空间
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_queue * 2,),
            dtype=np.float32,
        )

        self.state = None

    def reset(self, seed=None, options=None):
        # 在每个episode开始时，环境会被重置到初始状态。这里我们重新采样用户请求数量和无线传输速率，
        super().reset(seed=seed)
        self.R_ready = self._sample_requests()
        self._sample_request_profile()
        # 随机产生每类请求的数量，范围在lambda_low和lambda_high之间，模拟不同的负载情况
        self.R_wireless = float(self.np_random.uniform(self.R_rl_low, self.R_rl_high))
        self._update_server_transmission_rates()

        # 随机生成当前无线带宽
        self.server_data_mem_available = self.server_data_mem_cap.copy()
        self.server_llm_mem_available = self.server_llm_mem_cap.copy()
        self.server_workload[:] = 0.0
        self.L[:, :] = 0.0
        self.llm_last_used[:, :] = 0.0
        self.time_index = 0

        self.average_count = 0.0
        self.average_delay = 0.0
        self.last_server_choice[:] = 0
        self.last_llm_choice[:] = 0

        self.state = self._build_observation()
        return self.state.copy(), {}

    # 在每个时间步，环境会根据智能体的动作更新状态并计算奖励。
    # 智能体的动作是一个长度为num_queue*2的向量，
    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != self.num_queue * 2:
            raise ValueError(
                f"Expected action size {self.num_queue * 2}, got {action.size}."
            )

        server_idx, llm_idx = self._decode_action(action)
        self.last_server_choice = server_idx
        self.last_llm_choice = llm_idx

        self.time_index += 1
        self.server_workload *= self.workload_decay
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
        eviction_count = 0.0
        memory_violation = 0.0

        for task_id in range(self.num_queue):
            req_count = float(self.R_ready[task_id])
            if req_count <= 0:
                continue

            server = int(server_idx[task_id])
            llm = int(llm_idx[task_id])

            deployed, deploy_cost, evicted, violation = self._ensure_llm_deployed(
                server, llm
            )
            deployment_cost += deploy_cost
            eviction_count += evicted
            memory_violation += violation
            if not deployed:
                failed_requests += req_count
                continue
            if deploy_cost > 0.0:
                deployment_count += 1.0
            self.llm_last_used[server, llm] = float(self.time_index)

            data_used[server] += req_count * float(self.task_data_size[task_id])
            token_load = req_count * float(self.task_token_demand[task_id])
            self.server_workload[server] += token_load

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
            - 0.05 * eviction_count
        )

        self._update_average_delay(avg_delay)

        self.R_ready = self._sample_requests()
        self._sample_request_profile()
        self.R_wireless = float(self.np_random.uniform(self.R_rl_low, self.R_rl_high))
        self._update_server_transmission_rates()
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
            "eviction_count": eviction_count,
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
                self.llm_hidden_size[i] = self._read_float(row, "hidden_size", 4096.0)
                self.llm_num_layers[i] = self._read_float(row, "num_hidden_layers", 32.0)
                self.llm_num_attention_heads[i] = self._read_float(
                    row, "num_attention_heads", 32.0
                )
                self.llm_vocab_size[i] = self._read_float(row, "vocab_size", 32000.0)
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
                self.llm_hidden_size[i] = 4096.0 * scale
                self.llm_num_layers[i] = 32.0
                self.llm_num_attention_heads[i] = 32.0
                self.llm_vocab_size[i] = 32000.0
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

    def _update_server_transmission_rates(self):
        base_rate = float(self.R_wireless)
        self.server_transmission_rate = np.clip(
            base_rate * self.server_link_factor,
            self.R_rl_low,
            self.R_rl_high * float(np.max(self.server_link_factor)),
        ).astype(np.float32)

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
                    self.server_transmission_rate
                    / max(self.R_rl_high * float(np.max(self.server_link_factor)), 1e-6),
                    0.0,
                    1.0,
                ),
                np.clip(
                    self.tau_max / np.maximum(self.base_tau_max * 1.5, 1e-6),
                    0.0,
                    1.0,
                ),
                np.clip(
                    self.task_data_size
                    / np.maximum(self.base_task_data_size * 1.8, 1e-6),
                    0.0,
                    1.0,
                ),
                np.clip(
                    self.task_input_tokens
                    / np.maximum(self.base_task_input_tokens * 1.8, 1e-6),
                    0.0,
                    1.0,
                ),
                np.clip(
                    self.task_output_tokens
                    / np.maximum(self.base_task_output_tokens * 1.8, 1e-6),
                    0.0,
                    1.0,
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

    def _sample_request_profile(self):
        self.tau_max = self._jitter_positive(
            self.base_tau_max, self.tolerance_jitter, min_scale=0.6, max_scale=1.5
        )
        self.task_data_size = self._jitter_positive(
            self.base_task_data_size, self.data_size_jitter, min_scale=0.5, max_scale=1.8
        )
        self.task_input_tokens = np.round(
            self._jitter_positive(
                self.base_task_input_tokens,
                self.input_token_jitter,
                min_scale=0.4,
                max_scale=1.8,
            )
        ).astype(np.float32)
        self.task_output_tokens = np.round(
            self._jitter_positive(
                self.base_task_output_tokens,
                self.output_token_jitter,
                min_scale=0.4,
                max_scale=1.8,
            )
        ).astype(np.float32)
        self.task_token_demand = self.task_input_tokens + self.task_output_tokens

    def _jitter_positive(self, base_values, jitter, min_scale, max_scale):
        scale = self.np_random.lognormal(
            mean=0.0, sigma=float(jitter), size=base_values.shape
        )
        scale = np.clip(scale, min_scale, max_scale)
        return (base_values * scale).astype(np.float32)

    def _decode_action(self, action):
        action = np.clip(action, 0.0, 0.999999).reshape(self.num_queue, 2)
        server_idx = np.floor(action[:, 0] * self.num_server).astype(np.int32)
        llm_idx = np.floor(action[:, 1] * self.num_llm).astype(np.int32)
        server_idx = np.clip(server_idx, 0, self.num_server - 1)
        llm_idx = np.clip(llm_idx, 0, self.num_llm - 1)
        return server_idx, llm_idx

    def _ensure_llm_deployed(self, server, llm):
        if self.L[server, llm] >= 0.5:
            return True, 0.0, 0.0, 0.0

        mem_need = float(self.llm_mem_demand[llm])
        evicted = 0.0
        if self.server_llm_mem_available[server] < mem_need:
            evicted = self._evict_llms_for_memory(server, mem_need)

        if self.server_llm_mem_available[server] >= mem_need:
            self.L[server, llm] = 1.0
            self.server_llm_mem_available[server] -= mem_need
            return True, self._deployment_cost(llm), evicted, 0.0

        violation = mem_need - float(self.server_llm_mem_available[server])
        return False, 0.0, evicted, violation

    def _evict_llms_for_memory(self, server, mem_need):
        evicted = 0.0
        deployed = np.flatnonzero(self.L[server] >= 0.5)
        if deployed.size == 0:
            return evicted

        order = deployed[np.argsort(self.llm_last_used[server, deployed])]
        for old_llm in order:
            if self.server_llm_mem_available[server] >= mem_need:
                break
            self.L[server, old_llm] = 0.0
            self.llm_last_used[server, old_llm] = 0.0
            self.server_llm_mem_available[server] += self.llm_mem_demand[old_llm]
            evicted += 1.0
        return evicted

    def _estimate_delay(self, task_id, server, llm):
        req_count = float(self.R_ready[task_id])
        s1 = float(self.task_input_tokens[task_id])
        s2 = float(self.task_output_tokens[task_id])
        hidden_size = float(self.llm_hidden_size[llm])
        num_layers = float(self.llm_num_layers[llm])
        vocab_size = float(self.llm_vocab_size[llm])
        attention_heads = max(float(self.llm_num_attention_heads[llm]), 1.0)
        n_max = max(float(self.n_max), 1.0)

        # T_llm = max(F_token / V_peak, D_token / BM_mem)
        f_encoder = (num_layers / n_max) * (
            self.alpha1 * hidden_size * n_max ** 2
            + self.alpha2 * hidden_size * n_max
        ) + s1 * vocab_size * hidden_size

        decoder_sum = (
            self.beta1 * hidden_size ** 2 * s2 * (s2 + 1.0) / 2.0
            + self.beta2 * hidden_size * s2 * (s2 + 1.0) * (2.0 * s2 + 1.0) / 6.0
            + self.beta3 * hidden_size * s2 * (s2 + 1.0) / 2.0
        )
        f_decoder = (s1 / n_max) * num_layers * decoder_sum + (
            s1 / n_max
        ) * hidden_size * vocab_size
        f_token = f_encoder + f_decoder

        d_token = num_layers * (
            self.alpha1 * hidden_size ** 2
            + (
                self.beta1 * self.attention_bytes * s1 * hidden_size
                + self.beta2 * self.attention_bytes * s1 * attention_heads
            )
            + self.memory_access_lambda * self.attention_bytes * (s1 + s2) * hidden_size
        )

        v_peak = max(float(self.server_peak_compute[server]), 1e-6)
        bm_mem = max(float(self.server_mem_bandwidth[server]), 1e-6)
        t_llm = max(f_token / v_peak, d_token / bm_mem)
        selected_rate = max(float(self.server_transmission_rate[server]), 1e-6)
        transmission_delay = float(self.task_data_size[task_id]) * 8.0 / max(
            selected_rate, 1e-6
        )

        request_mem = req_count * float(self.task_data_size[task_id])
        model_mem = float(self.llm_mem_demand[llm])
        server_capacity = max(float(self.server_workload_cap[server]), 1e-6)
        server_load = max(float(self.server_workload[server]), 0.0)
        effective_compute = v_peak * max(0.05, 1.0 - server_load / server_capacity)
        resource_delay = (request_mem + model_mem) / max(effective_compute / 1e9, 1e-6)
        service_delay = max(t_llm, resource_delay)
        queue_delay = self._estimate_queue_delay(req_count, service_delay, server)

        return transmission_delay + service_delay + queue_delay

    def _estimate_queue_delay(self, req_count, service_delay, server):
        concurrent_capacity = max(float(self.llm_max_concurrency), 1.0)
        server_load_ratio = float(
            self.server_workload[server] / max(self.server_workload_cap[server], 1e-6)
        )
        arrival_pressure = req_count / max(concurrent_capacity, 1.0)
        utilization = min(
            self.queue_safety_cap,
            max(0.0, server_load_ratio) + arrival_pressure * service_delay,
        )
        return service_delay * utilization / max(concurrent_capacity * (1.0 - utilization), 1e-6)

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
