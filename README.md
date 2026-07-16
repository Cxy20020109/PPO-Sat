# PPO-Sat

本项目使用 PPO 进行计算卸载、资源分配，以及用户满意度感知的边缘服务器/LLM 部署实验。

## 安装依赖

```powershell
pip install -r requirements.txt
```

如果 `requirements.txt` 中的 PyTorch CUDA 版本安装失败，可以根据本机 CUDA 版本单独安装 PyTorch。

## 安装本地 Gym 环境

在项目根目录执行：

```powershell
pip install -e .\gym-md1
```

## Workload 负载模式说明

当前环境支持两种负载模式：

- 随机 workload：环境自动随机生成每类任务的请求数量、输入 token、输出 token、数据大小和最大容忍时延。
- 阿里 workload：环境读取 `dataset/alibaba_workload.csv` 中的轨迹数据，按照数据集中的时间片请求负载进行训练。

`dataset/alibaba_workload.csv` 中主要字段包括：

- `slot`：时间片编号。
- `task_id`：任务类型编号。
- `request_count`：当前时间片该任务类型的请求数量。
- `input_tokens`：输入 token 数。
- `output_tokens`：输出 token 数。
- `data_size`：任务数据大小。
- `tau_max`：最大可容忍时延。

简单理解：不加 `--trace-path` 时，环境使用随机负载；加上 `--trace-path dataset\alibaba_workload.csv` 时，环境使用阿里数据集负载轨迹。

## 运行 PPO

用户满意度感知的 LLM 部署逻辑在 `gym_md1/MD1Joint-v0` 环境中，所以运行时需要显式指定：

```powershell
--env-id gym_md1/MD1Joint-v0
```

### 随机 workload 短测试

```powershell
python .\PPO\ppo-md1.py --env-id gym_md1/MD1Joint-v0 --total-timesteps 10000 --num-steps 512 --num-minibatches 8
```

### 阿里 workload 短测试

```powershell
python .\PPO\ppo-md1.py --env-id gym_md1/MD1Joint-v0 --trace-path dataset\alibaba_workload.csv --total-timesteps 10000 --num-steps 512 --num-minibatches 8
```

### 随机 workload 正式训练

```powershell
python .\PPO\ppo-md1.py --env-id gym_md1/MD1Joint-v0 --total-timesteps 300000
```

```
时延记录开关
--delay-log-path runs/delay_detail.csv
```

### 阿里 workload 正式训练

```powershell
python .\PPO\ppo-md1.py --env-id gym_md1/MD1Joint-v0 --trace-path dataset\alibaba_workload.csv --total-timesteps 5000000
```

## 查看训练曲线，tensorboard运行指标

```powershell
tensorboard --logdir runs
```

浏览器打开：

```text
http://localhost:6006
```

重点关注以下 TensorBoard 指标：

- `charts/average_satisfaction`：平均用户满意度。
- `charts/average_delay`：平均时延。
- `charts/average_cost`：平均调用成本。
- `charts/average_delay_score`：平均时延得分。
- `charts/average_user_experience`：平均用户体验。
- `charts/success_rate`：请求成功率。
- `charts/delay_violation_rate`：超时率。

