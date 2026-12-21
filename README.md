# DreamWaQ (IsaacLab)

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![IsaacLab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

在 [IsaacLab](https://github.com/isaac-sim/IsaacLab) 上复现 **DreamWaQ（ICRA 2023）** 原始实现的盲式四足运动策略，机器人平台为 Unitree **Aliengo**。

## 演示

<div align="center">

| <div align="center"> 混合地形行走 </div> | <div align="center"> 越障/下台阶 </div> |
|--- | --- |
| <img src="docs/media/dreamwaq.gif" width="420px"> | <img src="docs/media/dream2.gif" width="420px"> |

</div>

## 方法要点

- **盲策略**：policy 只使用本体感知历史，不使用任何外感知（无深度相机、无高度图输入）。
- **CENet + β-VAE**：用上下文辅助估计网络从本体感知历史中显式估计线速度，并通过变分自编码器的重构/KL 辅助损失提供自监督信号。
- **非对称 Actor-Critic**：critic 在训练阶段使用特权观测（线速度、全身接触力、高度扫描），部署时不需要。
- **PPO**：超参对齐参考实现 `legged_robot_config.py` 的学步配置。

观测布局（`tasks/dreamwaq/dreamwaq_observations.py`）：

| 观测组 | 维度 | 组成 |
|---|---|---|
| `policy` | 270 | 当前 45 维本体感知 + 5 帧历史 × 45 维 |
| `critic` | 286 | 45 维本体感知 + 3 维线速度 + 3×17 维全身接触力 + 187 维高度扫描（17×11） |

任务规格：

- 动作：12 个关节位置目标，`scale=0.25`，`use_default_offset=True`，默认无动作延迟通道
- 命令：x/y/yaw 三轴独立均匀采样 [-1, 1]，10 s 重采样，`|v_xy| < 0.2` 置零
- 地形：混合地形（平地/坡/台阶/离散障碍等），`max_init_terrain_level=5` 课程
- 奖励：12 项，权重照搬参考实现（线速度/角速度跟踪、z 速度、xy 角速度、姿态、关节加速度、机身高度、腾空时间、动作变化率、关节功率、平滑度、功率分配）
- 域随机化：摩擦、质量、质心、电机强度、Kp/Kd 启动随机化；interval 外部推力扰动

训练超参（`tasks/dreamwaq/dreamwaq_rl_cfg.py`）：

| 项目 | 取值 |
|---|---|
| `num_steps_per_env` / `max_iterations` | 24 / 3000 |
| `save_interval` / `log_interval` | 50 / 1 |
| learning rate | 1e-3，adaptive（`desired_kl=0.01`） |
| epochs / mini-batches | 5 / 4 |
| `clip_param` / `gamma` / `lam` / `entropy_coef` | 0.2 / 0.99 / 0.95 / 0.01 |
| actor / critic 隐层 | [512, 256, 128]，ELU |
| CENet 编码器 / latent | [128, 64] / 16 |
| VAE β | 1.0 |

## 目录结构

```text
DreamWaQ_IsaacLab/
├── scripts/rsl_rl/
│   ├── train_parkour.py              # 训练入口（--task dreamwaq）
│   └── play_parkour.py               # 回放/可视化入口
├── docs/media/                       # README 演示 GIF
└── source/unitree_rl_lab/
    ├── setup.py / config/extension.toml
    └── unitree_rl_lab/
        ├── tasks/dreamwaq/           # 任务定义：env/观测/奖励/地形/事件/RL 配置
        ├── tasks/parkour/aliengo/    # Aliengo 场景与观测基类（被 DreamWaQ 复用）
        ├── tasks/dreamwaq_pp/        # 仅保留地形高度场工具函数
        ├── parkour_rsl_rl/           # vendored rsl_rl：DreamWaQOriginalAC / PPO / Runner
        ├── parkour_isaaclab/         # 环境基类、地形生成、管理器扩展
        ├── parkour_vec_env.py        # 观测分段包装器
        └── assets/robots/aliengo/    # Aliengo URDF + meshes + d435.usd（已随仓库提供）
```

## 环境安装

### 0. 硬件与系统要求

- Ubuntu 22.04，NVIDIA 驱动 ≥ 570（本项目在 580.178.04 上验证）
- GPU：显存 ≥ 8 GB（可视化回放）；训练建议 ≥ 16 GB（`--num_envs 4096`）
- 内存：建议 ≥ 32 GB，否则训练 + 回放同时运行容易触发 swap/OOM
- 磁盘：≥ 30 GB（Isaac Sim 本体约 20 GB）

### 1. 创建 conda 环境

```bash
conda create -n env_isaaclab python=3.11 -y
conda activate env_isaaclab
pip install --upgrade pip
```

### 2. 安装 Isaac Sim 5.1.0

```bash
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
```

### 3. 安装 Isaac Lab 2.3.0

```bash
git clone https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab
git checkout v2.3.0
./isaaclab.sh --install
cd ~
```

> 也可以参考官方文档安装：<https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html>

### 4. 安装本仓库

```bash
git clone https://github.com/lcf66/DreamWaQ_IsaacLab.git
cd DreamWaQ_IsaacLab

# 方式一（推荐）：以 editable 模式安装到当前 conda 环境
pip install -e source/unitree_rl_lab
```

如果不想安装，也可以在**每个新终端**里用 `PYTHONPATH` 代替：

```bash
cd DreamWaQ_IsaacLab
export PYTHONPATH=$PWD/source/unitree_rl_lab:$PYTHONPATH
```

> 注意：必须保证导入的是本仓库的 `unitree_rl_lab`。如果同一环境里已有其它 `unitree_rl_lab` 的
> editable 安装，`PYTHONPATH` 的优先级更高，或用
> `python -c "import unitree_rl_lab; print(unitree_rl_lab.__file__)"` 在 Isaac Sim 启动后确认路径。

### 5. 关于机器人资产

Aliengo 的 URDF、mesh 和 `d435.usd` 已经包含在
`source/unitree_rl_lab/unitree_rl_lab/assets/robots/aliengo/` 中，**不需要**再下载
`unitree_ros` / `unitree_model`，也不需要修改 `UNITREE_ROS_DIR`。

### 6. 验证安装

跑 1 次迭代、16 个环境做冒烟测试：

```bash
python scripts/rsl_rl/train_parkour.py --task dreamwaq --num_envs 16 --max_iterations 1 --headless
```

正常输出会打印一行：

```text
[INFO] task=Unitree-Aliengo-DreamWaQ-v0 | num_obs=270 | num_privileged_obs=286 | num_actions=12 | num_envs=16 | device=cuda:0
```

随后打印网络结构与参数总量（约 565 k）。

## 训练

```bash
python scripts/rsl_rl/train_parkour.py --task dreamwaq --num_envs 4096 --headless
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--task` | 任务名，固定为 `dreamwaq`（`Unitree-Aliengo-DreamWaQ-v0`） |
| `--num_envs` | 并行环境数，默认由配置决定；显存不足时先降这个 |
| `--max_iterations` | 覆盖配置里的 3000 次迭代 |
| `--seed` | 随机种子，默认 42 |
| `--run_name` | 追加到日志目录名的后缀，便于区分实验 |
| `--headless` | 不打开可视化窗口（训练建议开启） |
| `--device` | 例如 `cuda:0` |
| `--resume --checkpoint <path>` | 从 checkpoint 续训 |
| `--ckpt_manipulator <func>` | 续训前改写 checkpoint，取值是 `parkour_rsl_rl/utils/ckpt_manipulator.py` 中的函数名 |

日志与模型保存在：

```text
logs/parkour_rsl_rl/parkour_aliengo_dreamwaq/<YYYY-MM-DD_HH-MM-SS>[_run_name]/
├── model_*.pt                    # 每 50 次迭代保存一次
└── events.out.tfevents.*         # tensorboard 记录
```

查看曲线：

```bash
tensorboard --logdir logs/parkour_rsl_rl
```

续训示例（`<RUN_DIR>` 指你自己训练产生的日志目录，见上方路径规则）：

```bash
python scripts/rsl_rl/train_parkour.py --task dreamwaq --num_envs 4096 --headless \
  --resume --checkpoint logs/parkour_rsl_rl/parkour_aliengo_dreamwaq/<RUN_DIR>/model_3000.pt
```

> 仓库不附带任何预训练模型（`logs/` 不入库），刚 `git clone` 下来时没有可用 checkpoint，
> 需要先按上面的命令训练并产生 `model_*.pt`，之后才能续训或回放。

## Play 可视化回放

先训练出 checkpoint 再回放（`<RUN_DIR>` 换成自己的目录名）：

```bash
# 训练完成后可用下面的命令找到最新 checkpoint
ls -t logs/parkour_rsl_rl/parkour_aliengo_dreamwaq/*/model_*.pt | head -1
```

带窗口可视化（默认不 headless 就会弹出 Isaac Sim 窗口）：

```bash
python scripts/rsl_rl/play_parkour.py --task dreamwaq \
  --checkpoint logs/parkour_rsl_rl/parkour_aliengo_dreamwaq/<RUN_DIR>/model_3000.pt \
  --num_envs 4
```

无窗口批量回放（只跑数值、最省显存）：

```bash
python scripts/rsl_rl/play_parkour.py --task dreamwaq \
  --checkpoint <你的 model_*.pt 绝对或相对路径> --num_envs 4 --headless --rendering_mode performance
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--checkpoint` | 必填，`model_*.pt` 路径 |
| `--num_envs` | 回放环境数，默认 16；可视化时建议 4~8 |
| `--num_steps` | 跑固定步数后退出，`0` 表示一直跑到关闭窗口 |
| `--rendering_mode` | `performance` / `balanced` / `quality`，可视化卡顿时降级 |
| `--headless` | 不弹窗口，配合 `--num_steps` 做批量统计 |

说明：

- `play_parkour.py` 使用 `Unitree-Aliengo-DreamWaQ-Play-v0`：默认 16 个环境，单回合 60 s，
  地形改为 2×20 随机难度（展示全部难度），并关闭启动域随机化与观测噪声，便于稳定观察。
- 回放不写日志目录，只读取 checkpoint，因此可以和训练任务并存（但两者共享同一块 GPU，
  显存不足时先被杀掉的是回放进程）。
- 远程/无显示环境需要确保 `DISPLAY` 可用；纯服务器环境请加 `--headless`。

## 常见问题

1. **`ModuleNotFoundError: No module named 'unitree_rl_lab'`**
   没有执行 `pip install -e source/unitree_rl_lab`，也没有设置 `PYTHONPATH`。

2. **`CUDA out of memory`**
   降低 `--num_envs`；训练与回放同时跑时把回放降到 `--num_envs 4 --headless`。

3. **窗口不弹出 / `Failed to create display`**
   确认 `echo $DISPLAY` 有值（如 `:0`、`:1`），并且不是在无 X11 的会话里启动。

4. **训练曲线一直很低**
   DreamWaQ 依赖本体历史，`history_length=5` 与 `proprio_dim=45` 必须和
   `dreamwaq_observations.py` 中的观测顺序严格一致，改动观测后不要手工改这两项。

5. **换机器人 / 换地形**
   机器人来自 `tasks/parkour/aliengo/default_aliengo_cfg.py`，地形来自
   `tasks/dreamwaq/dreamwaq_terrains.py`；修改后需同步 `policy`/`critic` 维度。

## 致谢

- [IsaacLab](https://github.com/isaac-sim/IsaacLab)：训练与仿真基础框架
- [DreamWaQ](https://github.com/Acxel0123/DreamWaQ)：原始论文与参考实现（ICRA 2023）
- [robot_lab](https://github.com/fan-ziqi/robot_lab)：本项目 parkour 框架结构参考

## 引用

```bibtex
@inproceedings{nahrendra2023dreamwaq,
  title     = {DreamWaQ: Learning Blind Locomotion Control for Quadruped Robots with Proprioception},
  author    = {Nahrendra, I Made Aswin and Yu, Byeongho and Myung, Hyun},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2023}
}
```
