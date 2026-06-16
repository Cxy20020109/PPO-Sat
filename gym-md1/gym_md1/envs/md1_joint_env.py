import os
import ast
import csv
import gymnasium as gym
import gymnasium.spaces as spaces
import numpy as np


class MD1JointEnv(gym.Env):
    
    def __init__(self, render_mode=None, num_queue=8, num_llm=10):
        
        self.num_queue = num_queue    # 队列（用户请求类型）数量
        self.time_slot = 600          # 时隙 600s
        self.lambda_low = 15          # 时隙内请求到达率 λ 最小 15
        self.lambda_high = 25         # 时隙内请求到达率 λ 最大 25
        self.Fc_low = 10 * 1024       # 边缘服务器计算能力最小 10T FLOPS
        self.Fc_high = 15 * 1024      # 边缘服务器计算能力最大 20T FLOPS
        self.R_rl_low = 5            # 基站-边缘服务器无线带宽最小 10Mbps
        self.R_rl_high = 10          # 无线带宽最大 20Mbps
        self.min_partition = 0.0     # 请求卸载比例最小 0（全部本地执行）
        self.max_partition = 1.0     # 请求卸载比例最大 1（全部卸载到边缘）

        # 边缘服务器与 LLM 数量（必须先定义，后面很多状态依赖它们的维度）
        self.num_server = 1          # 边缘服务器数量（后续可扩展）
        self.num_llm = num_llm       # 可部署的 LLM 模型数量

        # 1) 服务器外存/显存容量（示例值，可根据论文再调整）
        self.server_mem = np.array([100.0] * self.num_server, dtype=np.float32)   # 例子：100 GB 外存

        # 2) 服务器工作负载上限（比如每个时隙最大 tokens 或请求数）
        self.server_workload_cap = np.array([1e5] * self.num_server, dtype=np.float32)

        # 3) 用户满意度下限（之后你可以从文件里读具体值）
        self.satisfaction_min = 0.8  # 例子：希望平均满意度 >= 0.8

        # D_mem^t: 各边缘服务器当前可用于保存数据的外存（按服务器维度）
        self.D_mem = np.zeros(self.num_server, dtype=np.float32)
        # D_in^t: 各边缘服务器用来保存 LLM 的显存（按服务器维度）
        self.D_in = np.zeros(self.num_server, dtype=np.float32)
        # R_ready^t: 各基站用户请求队列（按基站 / 业务队列维度）
        self.R_ready = np.zeros(self.num_queue, dtype=np.float32)
        # W_load^t: 各边缘服务器上 LLM 的累积 token 计算负载（聚合到服务器维度）
        self.W_load = np.zeros(self.num_server, dtype=np.float32)
        # L_t: 二维向量，用于表示服务器中的 LLM 部署情况，形状为[num_server, num_llm]
        self.L = np.zeros((self.num_server, self.num_llm), dtype=np.float32)

        # 基础用户请求类型信息[最大容忍时延 tau_max(秒), 平均请求数据量(Mb，对应 W_ij^input/W_ij^output),
        #  所需计算量(GFLOPS，用来近似一次请求在边缘侧的计算开销)]
        # 这里给出一组可调的占位参数，你可以根据论文中的具体实验表格再精细修改：
        #   1 写作类      2 角色扮演类   3 推理类       4 数学类
        #   5 编程类      6 提取类       7 STEM 类      8 人文科学类
        base_task_info = [
            [0.8, 1.2, 20],  # 写作：文本较长，容忍时延略大，计算量中等
            [0.8, 1.0, 22],  # 角色扮演：对话较长，计算量中等偏上
            [0.6, 0.6, 35],  # 推理：文本适中，但推理计算更重
            [0.7, 0.5, 40],  # 数学：文本较短，推理/公式计算较重
            [0.5, 0.4, 32],  # 编程：代码长度中等，分析/生成计算中等偏上
            [0.3, 0.25, 12], # 提取：文本较短，计算和时延要求都较小
            [0.6, 0.7, 38],  # STEM：内容复杂，文本和计算均较高
            [0.6, 0.8, 28],  # 人文科学：文本较长，计算量中等
        ]
        # 用户请求参数自定义
        self.task_info = [[0.0, 0.0, 0.0] for _ in range(self.num_queue)]
        for i in range(self.num_queue):
            if i < len(base_task_info):
                self.task_info[i] = base_task_info[i]
            else:
                self.task_info[i] = base_task_info[-1]

        self.average_delay = 0.0    #总延时
        self.average_count = 0.0    #总时间步

        self.state = None

        # 观测的上下限
        ob_high = np.array(
            [
                *([self.lambda_high] * self.num_queue),
                self.R_rl_high,
                self.Fc_high,
                *([1.0] * self.num_server),  # D_mem / server_mem_cap
                *([1.0] * self.num_server),  # D_in  / server_in_cap
                *([1.0] * self.num_server),  # W_load / server_workload_cap
            ]
        )
        ob_low  = np.array(
            [
                *([self.lambda_low] * self.num_queue),
                self.R_rl_low,
                self.Fc_low,
                *([0.0] * self.num_server),
                *([0.0] * self.num_server),
                *([0.0] * self.num_server),
            ]
        )
        self.observation_space = spaces.Box(low=ob_low, high=ob_high, dtype=np.float32)

        # 动作空间：对每个请求类型同时选择“边缘服务器 index + LLM index”
        # 为兼容 PPO 连续动作，这里使用长度为 2*num_queue 的连续向量：
        #   action[2*k]   ∈ [0,1] -> 第 k 类请求选择的边缘服务器索引
        #   action[2*k+1] ∈ [0,1] -> 第 k 类请求选择的 LLM 模型索引
        # 在 step() 中会将其离散化到 [0, num_server-1] / [0, num_llm-1]
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_queue * 2,),
            dtype=np.float32,
        )

        # ========= LLM 特征参数（对应论文 1.2 节 Li 的各个分量） =========
 
        # ARC_i: 模型架构类型/标识
        self.llm_arc = np.zeros(self.num_llm, dtype=np.float32)
        # H_i: 隐层数或深度
        self.llm_hidden_layers = np.zeros(self.num_llm, dtype=np.float32)
        # N_trans^i: Transformer 层的数目
        self.llm_n_trans = np.zeros(self.num_llm, dtype=np.float32)
        # a_i: 注意力头数等结构参数
        self.llm_head_num = np.zeros(self.num_llm, dtype=np.float32)
        # V_i^d: 模型维度 / 参数规模
        self.llm_model_dim = np.zeros(self.num_llm, dtype=np.float32)
        # M_i: 可处理的任务类别数或能力指标
        self.llm_task_capacity = np.zeros(self.num_llm, dtype=np.float32)
        # ACC_i: 精度或响应质量指标（向量形式，稍后根据 csv 维度初始化）
        self.llm_acc = None
        # p_i^model: 模型初始价格系数
        self.llm_price_model = np.zeros(self.num_llm, dtype=np.float32)
        # c_i: 成本系数
        self.llm_cost_coeff = np.zeros(self.num_llm, dtype=np.float32)
        # V_i^{Dmem}: 显存占用或内存需求（例如 FP16 显存大小）
        self.llm_mem_demand = np.zeros(self.num_llm, dtype=np.float32)
        # R_i^{Ntrans}: 处理 token 的速率 / 计算能力近似指标
        self.llm_token_rate = np.zeros(self.num_llm, dtype=np.float32)
        # K_i^{max}: 最大并发请求数
        self.llm_max_concurrent = np.zeros(self.num_llm, dtype=np.float32)

        # ========= 3. 从数据集读取实际 LLM 参数 =========
        # 模型参数文件路径：项目根目录下 dataset/model_param.csv
        try:
            # __file__ 通常为 .../gym-md1/gym_md1/envs/md1_joint_env.py
            # 向上四级目录，得到整个项目根目录
            project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            )
            csv_path = os.path.join(project_root, "dataset", "model_param.csv")
            print("[MD1JointEnv] CSV path:", csv_path, "exists=", os.path.exists(csv_path))

            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"model_param.csv not found at {csv_path}")

            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            num_loaded = min(self.num_llm, len(rows))

            # 保存模型名称，便于调试
            self.llm_names = [rows[i]["model"] for i in range(num_loaded)]

            # architectures 映射为简单的整数 id
            arc_index = {}
            for i in range(num_loaded):
                row = rows[i]

                arc = str(row["architectures"])
                if arc not in arc_index:
                    arc_index[arc] = float(len(arc_index) + 1)
                self.llm_arc[i] = arc_index[arc]

                # num_hidden_layers 作为隐层/Transformer 深度
                self.llm_hidden_layers[i] = float(row["num_hidden_layers"])
                self.llm_n_trans[i] = float(row["num_hidden_layers"])

                # 注意力头数
                self.llm_head_num[i] = float(row["num_attention_heads"])

                # hidden_size 作为模型维度 V_i^d
                self.llm_model_dim[i] = float(row["hidden_size"])

                # memory_fp16_gb 作为显存/内存需求 V_i^{Dmem}
                if "memory_fp16_gb" in row:
                    self.llm_mem_demand[i] = float(row["memory_fp16_gb"])

                # intermediate_size 近似表征计算量/吞吐能力，用作 R_i^{Ntrans}
                self.llm_token_rate[i] = float(row["intermediate_size"])

                # llm_acc 是一个字符串形式的列表，例如 "[8,9,7,...]"
                acc_raw = row.get("llm_acc", "").strip()
                if acc_raw:
                    try:
                        acc_list = ast.literal_eval(acc_raw)
                        acc_arr = np.array(acc_list, dtype=np.float32)

                        # 首次解析时，根据维度初始化 llm_acc 矩阵
                        if self.llm_acc is None:
                            acc_dim = acc_arr.shape[0]
                            self.llm_acc = np.zeros((self.num_llm, acc_dim), dtype=np.float32)

                        self.llm_acc[i, : acc_arr.shape[0]] = acc_arr
                    except Exception as e:
                        print("[MD1JointEnv] Failed to parse llm_acc for model", self.llm_names[i], "error:", e)

                # 其它未在 csv 中出现的量（价格系数、并发数等）暂时保持默认值，
                # 后续可根据实验需要单独设置或由外部配置文件提供。
        except Exception as e:
            print("[MD1JointEnv] Failed to load LLM parameters from CSV:", e)

        # 如果没有成功从 csv 初始化 llm_acc，则给一个退化的一维零向量占位
        if self.llm_acc is None:
            self.llm_acc = np.zeros((self.num_llm, 1), dtype=np.float32)

    def reset(self, seed=None, options=None):
        # 初始化随机数生成器
        super().reset(seed=seed)
        # 1) 网络侧状态：每个 episode 开始时重新采样到达率和无线/算力参数
        base_high = np.array(
            [
                *([self.lambda_high] * self.num_queue),
                self.R_rl_high,
                self.Fc_high,
            ],
            dtype=np.float32,
        )
        base_low = np.array(
            [
                *([self.lambda_low] * self.num_queue),
                self.R_rl_low,
                self.Fc_low,
            ],
            dtype=np.float32,
        )
        # base_state 基础网络侧状态
        base_state = self.np_random.uniform(
            low=base_low, high=base_high, size=(self.num_queue + 2,)
        )
        # 到达率取整，保持与原环境一致
        base_state[0 : self.num_queue] = np.round(base_state[0 : self.num_queue])

        # 2) LLM 部署相关状态在每个 episode 开始时清零
        self.D_mem[:] = 0.0
        self.D_in[:] = 0.0
        self.R_ready[:] = 0.0
        self.W_load[:] = 0.0
        self.L[:, :] = 0.0

        # 服务器侧 LLM 部署状态（归一化后放入观测，这里初始全 0）
        tail_state = np.zeros(3 * self.num_server, dtype=np.float32)
        self.state = np.concatenate([base_state, tail_state], axis=0)

        self.average_count = 0.0
        self.average_delay = 0.0
        return np.array(self.state, dtype=np.float32), {}

    def step(self, action):
        # 当前状态中的到达率和无线/算力参数
        lambda_t = [self.state[i] for i in range(self.num_queue)]
        R_wireless = self.state[self.num_queue]
        Fc = self.state[self.num_queue + 1]

        # === 1. 解析动作：为每类请求选择 (server, llm) ===
        action = np.clip(np.array(action, dtype=np.float32), 0.0, 0.999999)
        action = action.reshape(self.num_queue, 2)
        server_idx = (action[:, 0] * self.num_server).astype(int)
        llm_idx = (action[:, 1] * self.num_llm).astype(int)

        # 记录最新的服务器/LLM 选择，便于调试或后续统计
        self.last_server_choice = server_idx
        self.last_llm_choice = llm_idx

        # === 用户请求全部卸载到服务器端实现 ===
        x_t = np.ones(self.num_queue, dtype=np.float32)

        # === 3. 计算在“汇聚边缘算力 Fc”下的基准时延 ===
        fc = self.resource_allocation(x_t)
        base_delays = self.compute_delay(x_t, fc)  # 每类请求的基准总时延

        # === 4. 根据所选 LLM 的处理速率，对基准时延做加权调整 ===
        delays = self._compute_llm_adjusted_delays(base_delays, llm_idx)

        # 总时延
        D_t = self.compute_total_time(delays)
        self.compute_average(D_t)

        # === 5. 计算约束违约量：内存 / 负载 / 时延 / 满意度 ===
        (
            mem_violation,
            work_violation,
            delay_violation,
            avg_satisfaction,
            sat_violation,
        ) = self._compute_constraint_violations(lambda_t, server_idx, llm_idx, delays)

        # === 6. 奖励：总时延 + 四类约束的软惩罚 ===
        alpha_d = 1.0
        alpha_m = 10.0
        alpha_w = 10.0
        alpha_l = 10.0
        alpha_s = 10.0

        reward = -(
            alpha_d * D_t
            + alpha_m * mem_violation
            + alpha_w * work_violation
            + alpha_l * delay_violation
            + alpha_s * sat_violation
        )

        # === 7. 构造下一状态：[lambda, R, Fc] 重新采样，尾部带上当前 D_mem/D_in/W_load（归一化） ===
        base_high = np.array(
            [
                *([self.lambda_high] * self.num_queue),
                self.R_rl_high,
                self.Fc_high,
            ],
            dtype=np.float32,
        )
        base_low = np.array(
            [
                *([self.lambda_low] * self.num_queue),
                self.R_rl_low,
                self.Fc_low,
            ],
            dtype=np.float32,
        )
        base_state = self.np_random.uniform(
            low=base_low, high=base_high, size=(self.num_queue + 2,)
        )
        base_state[0 : self.num_queue] = np.round(base_state[0 : self.num_queue])

        # 服务器侧状态按容量归一化到 [0,1]
        d_mem_norm = np.clip(
            self.D_mem / np.maximum(self.server_mem, 1e-6), 0.0, 1.0
        )
        d_in_norm = np.clip(
            self.D_in / np.maximum(self.server_mem, 1e-6), 0.0, 1.0
        )
        w_load_norm = np.clip(
            self.W_load / np.maximum(self.server_workload_cap, 1e-6), 0.0, 1.0
        )
        tail_state = np.concatenate([d_mem_norm, d_in_norm, w_load_norm], axis=0)
        self.state = np.concatenate([base_state, tail_state], axis=0)

        return (
            np.array(self.state, dtype=np.float32),
            reward,
            False,
            False,
            {
                "average_delay": self.average_delay,
                "mem_violation": mem_violation,
                "work_violation": work_violation,
                "delay_violation": delay_violation,
                "satisfaction": avg_satisfaction,
            },
        )

    def _compute_llm_adjusted_delays(self, base_delays, llm_idx):
        """根据所选 LLM 的处理速率，对 MEC 基准时延做加权调整。

        输入：
            base_delays: 长度为 num_queue 的列表/数组，表示每类请求在 MEC 下的基准总时延
            llm_idx:      长度为 num_queue 的数组，第 k 类请求所选的 LLM 索引

        输出：
            delays:       调整后的每类请求总时延（列表）
        """
        delays = []
        if np.max(self.llm_token_rate) > 0:
            norm_rates = self.llm_token_rate / np.max(self.llm_token_rate)
        else:
            norm_rates = np.ones_like(self.llm_token_rate, dtype=np.float32)

        for k in range(self.num_queue):
            idx = llm_idx[k]
            rate = norm_rates[idx] if 0 <= idx < self.num_llm else 1.0
            speed_factor = 0.5 + 0.5 * rate  # ∈ (0.5,1]
            delays.append(base_delays[k] / speed_factor)

        return delays

    def _compute_constraint_violations(self, lambda_t, server_idx, llm_idx, delays):
        """计算本时隙内各类约束的违约量，并更新相关状态。

        - 更新：D_mem, D_in, W_load, L
        - 返回：内存 / 负载 / 时延 / 满意度的违约度量
        """
        mem_violation = 0.0
        work_violation = 0.0
        delay_violation = 0.0
        sat_sum = 0.0
        sat_cnt = 0

        # 本时隙的工作负载重新累计
        self.W_load[:] = 0.0

        for k in range(self.num_queue):
            s = server_idx[k]
            i = llm_idx[k]

            if 0 <= s < self.num_server and 0 <= i < self.num_llm:
                # LLM 首次在服务器 s 上部署，占用显存
                if self.L[s, i] < 0.5:
                    self.L[s, i] = 1.0
                    self.D_in[s] += self.llm_mem_demand[i]

                # 外存占用：按数据量 * 到达率近似
                self.D_mem[s] += self.task_info[k][1] * lambda_t[k]

                # 工作负载：按到达率 * 计算量近似
                self.W_load[s] += lambda_t[k] * self.task_info[k][2]

                # 时延约束：若超过最大容忍时间则视为违约
                tau_max = self.task_info[k][0]
                delay_violation += max(0.0, delays[k] - tau_max)

                # 用户满意度：使用该 LLM 的平均准确率作为满意度得分
                acc_vec = self.llm_acc[i]
                sat_k = float(np.mean(acc_vec))
                sat_sum += sat_k
                sat_cnt += 1

        for s in range(self.num_server):
            mem_violation += max(0.0, self.D_mem[s] - self.server_mem[s])
            work_violation += max(0.0, self.W_load[s] - self.server_workload_cap[s])

        avg_satisfaction = sat_sum / sat_cnt if sat_cnt > 0 else 0.0
        sat_violation = max(0.0, self.satisfaction_min - avg_satisfaction)

        return mem_violation, work_violation, delay_violation, avg_satisfaction, sat_violation

    def resource_allocation(self, x_t):
        # 算力分配算法
        # 目标：在算力总量 Fc 下，合理分配给各类请求，使得总时延最小
        lambda_t = [self.state[k] for k in range(self.num_queue)]
        R_wireless = self.state[self.num_queue]
        Fc = self.state[self.num_queue + 1]

        comp_resource = [x_t[k] * self.task_info[k][2] for k in range(self.num_queue)]
        total = 0
        for k in range(self.num_queue):
            total += lambda_t[k] * comp_resource[k]
        if total != 0:
            fc = [lambda_t[k] * comp_resource[k] * Fc / total for k in range(self.num_queue)]
            D_t_star = self.compute_delay(x_t, fc)
            while True:
                D_t = D_t_star[:]
                fc, D_t_star = self.sub_resource_allocation(x_t, fc, D_t_star)
                if self.compute_total_time(D_t) - self.compute_total_time(D_t_star) <= 1e-3:
                    break
            return fc
        else:
            return [0 for k in range(self.num_queue)]

    def sub_resource_allocation(self, x_t, fc, D_t_star):
        lambda_t = [self.state[i] for i in range(self.num_queue)]
        delta_D_minus = [0 for k in range(self.num_queue)]
        delta_D_plus = [0 for k in range(self.num_queue)]

        for k in range(self.num_queue):
            fc_minus = fc[:]
            fc_plus = fc[:]
            fc_minus[k] -= 100
            fc_plus[k] += 100
            D_k_minus = 0
            D_k_plus = 0

            if fc_minus[k] > lambda_t[k] * x_t[k] * self.task_info[k][2]:
                D_k_minus = self.compute_delay_single(x_t, fc_minus, k)
                if D_k_minus > self.task_info[k][0]:
                    D_k_minus = D_t_star[k]
            else:
                D_k_minus = D_t_star[k]
            D_k_plus = self.compute_delay_single(x_t, fc_plus, k)
            delta_D_minus[k] = D_k_minus - D_t_star[k]
            delta_D_plus[k] = D_t_star[k] - D_k_plus

        k_minus, k_plus = 0, 0
        for k in range(self.num_queue):
            if delta_D_minus[k_minus] > delta_D_minus[k]:
                k_minus = k
            if delta_D_plus[k_plus] < delta_D_plus[k]:
                k_plus = k

        if delta_D_plus[k_plus] > delta_D_minus[k_minus]:
            fc[k_plus] += 100
            fc[k_minus] -= 100
            D_t_star = self.compute_delay(x_t, fc)

        return fc, D_t_star

    def compute_delay(self, x_t, fc):
        lambda_t = [self.state[i] for i in range(self.num_queue)]
        R_wireless = self.state[self.num_queue]
        D_t = [0 for i in range(self.num_queue)]

        for i in range(self.num_queue):
            D_user = 0
            if x_t[i] != 1:
                u_user = self.Fe / (self.task_info[i][2] * (1 - x_t[i]))
                D_user = 1 / u_user + lambda_t[i] / (2 * u_user ** 2 * (1 - lambda_t[i] / u_user))

            D_trans = self.task_info[i][1] * x_t[i] / R_wireless

            D_edge = 0
            if 0 < x_t[i] < 1:
                u_edge = fc[i] / (self.task_info[i][2] * x_t[i])
                u_user = self.Fe / (self.task_info[i][2] * (1 - x_t[i]))
                if u_edge >= u_user:
                    D_edge = 1 / u_edge
                else:
                    D_edge = 1 / u_edge + lambda_t[i] / (2 * u_edge ** 2 * (1 - lambda_t[i] / u_edge))
            elif x_t[i] == 0:
                D_edge = 0
            else:
                u_edge = fc[i] / (self.task_info[i][2] * x_t[i])
                D_edge = 1 / u_edge + lambda_t[i] / (2 * u_edge ** 2 * (1 - lambda_t[i] / u_edge))

            D_t[i] = D_user + D_trans + D_edge

        return D_t

    def compute_delay_single(self, x_t, fc, k):
        lambda_t_k = self.state[k]
        R_wireless = self.state[self.num_queue]
        D_t_k = 0

        D_user = 0
        if x_t[k] != 1:
            u_user = self.Fe / (self.task_info[k][2] * (1 - x_t[k]))
            D_user = 1 / u_user + lambda_t_k / (2 * u_user ** 2 * (1 - lambda_t_k / u_user))

        D_trans = self.task_info[k][1] * x_t[k] / R_wireless

        D_edge = 0
        if 0 < x_t[k] < 1:
            u_edge = fc[k] / (self.task_info[k][2] * x_t[k])
            u_user = self.Fe / (self.task_info[k][2] * (1 - x_t[k]))
            if u_edge >= u_user:
                D_edge = 1 / u_edge
            else:
                D_edge = 1 / u_edge + lambda_t_k / (2 * u_edge ** 2 * (1 - lambda_t_k / u_edge))
        elif x_t[k] == 0:
            D_edge = 0
        else:
            u_edge = fc[k] / (self.task_info[k][2] * x_t[k])
            D_edge = 1 / u_edge + lambda_t_k / (2 * u_edge ** 2 * (1 - lambda_t_k / u_edge))

        D_t_k = D_user + D_trans + D_edge
        return D_t_k

    def compute_total_time(self, D_t):
        total = 0
        for k in range(self.num_queue):
            total += D_t[k]
        return total

    def compute_average(self, D_t):
        self.average_count += 1.0
        self.average_delay = (
            (self.average_count - 1) / self.average_count
        ) * self.average_delay + D_t / self.average_count

