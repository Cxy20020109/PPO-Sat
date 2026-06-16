# PPO-Sat

This project uses PPO for computation offloading, resource allocation, and user-satisfaction-aware edge/LLM deployment experiments.

## Install Dependencies

```shell
pip install -r requirements.txt
```

## Install the Gym Environment

```shell
cd gym-md1
python setup.py install
```

## Run PPO

```shell
python PPO/ppo-md1.py
```

## View Training Curves

```shell
tensorboard --logdir runs
```
