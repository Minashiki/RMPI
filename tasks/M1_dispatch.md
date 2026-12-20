# M1 派发：Square 图像检查点接入、原协议基线与可微采样器一致性

> 派发对象：Cursor。派发人：Claude。日期：2026-12-20。
> 本文件自包含。所有路径相对仓库根 `/home/minashiki/RMPI`，除非写明绝对路径。

## 0. 背景

本项目研究 RMPI（Response-Matched Policy Improvement），一种针对预训练连续动作生成策略的在线微调方法。方法与理论文档在 `Docs/response_matched_policy_improvement/`（只读）。第一批对照实验在 Robomimic Square（图像观测）上进行，起点为 FPO-control 公开的 Square 流匹配检查点 `trc7rbt0_step_110000`。

**M1 只做准备工作**：装环境、取权重、按原协议测基线、写可微采样器适配器并做一致性检查、实测吞吐。不实现任何训练算法。

用户已确定的事项：
- 只用 FPO K=10 检查点。原协议基线成功率是否落在 15%–75% 由 Claude 与用户判断。你只如实报告。
- 依赖装进现有 conda 环境 `RMPI`（Python 3.12.16），不换 Python 版本。
- 后续每个方法、每个训练种子的预算为 100 万环境步。本里程碑的吞吐测量用于估算这一预算的耗时。

## 1. 目标

1. 在 `RMPI` 环境中装好运行 FPO-control Square 图像评估所需的依赖。
2. 下载检查点 `trc7rbt0_step_110000`，按原协议测量基线成功率。
3. 实现可微采样器适配器，完成零更新一致性、全链 JVP、局部 VJP 检查。
4. 实测吞吐与各环节用时，估算正式运行耗时。
5. 整理后续里程碑需要的事实清单，每条注明出处。

## 2. 运行环境

- 只使用 conda 环境 `RMPI`：`~/anaconda3/envs/RMPI/bin/python`，或 `conda run -n RMPI ...`。目前环境里只有 pip、setuptools、wheel。
- **禁止**新建或删除 conda 环境，修改 base 及其他环境，或者更换 Python 版本。
- **若某个依赖在 Python 3.12 下无法安装或运行，且无法通过换用同一包的其他版本解决（解决方式不得改变算法行为），立即停下。** 在 delivery 中写明包名、版本、报错原文和可选方案。不要自行降级 Python、另建环境，也不要靠修改第三方代码的逻辑绕过。这是预期内的合法结果，不算违规。
- 硬件为 2 张 RTX 4090（24 GB），256 核，251 GB 内存。GPU0 上已有其他进程。M1 统一使用 `CUDA_VISIBLE_DEVICES=1`。
- torch 选用与驱动（595.71，CUDA 13.2）兼容的官方 CUDA wheel，并记录版本。
- 无头渲染使用 `MUJOCO_GL=egl`。若改用其他后端，写明原因。
- 不登录 W&B，不上传任何内容。所有运行都设 `WANDB_MODE=disabled`。
- 不要原样运行 FPO 的 `setup_env.sh`，它会在 thirdparty 中安装 miniconda 并新建 `fpo_manipulation` 环境。参照它的步骤，把依赖装进 `RMPI`。

## 3. 范围与步骤

### 3.1 第三方代码

- 将 `https://github.com/amazon-far/fpo-control` clone 到 `third_party/fpo-control`，初始化 Square 评估所需的子模块（如 robosuite、lerobot）。主仓库及各子模块的 commit 哈希记入 `env/third_party.lock`。
- 第三方目录原则上不改。若因 Python 3.12 兼容性不得不改，改动只能涉及兼容性，不得改算法、数值或默认参数。每处改动另存为 `env/patches/<name>.patch` 并在 delivery 中列出。能用外部包装解决的，就不改第三方代码。

### 3.2 安装依赖

- 装完后导出 `env/requirements-lock.txt`（`pip freeze`）。
- 在 `env/INSTALL.md` 按实际执行顺序写出可复现的安装命令。

### 3.3 权重与数据

- 用 gdown 从公开的 Google Drive 文件夹 `https://drive.google.com/drive/folders/1vQ3Tv-mwNZIFipp5Bv0SQlfYfIhlf8_t` 下载。只需要 `trc7rbt0_step_110000`，无法单独下载时可以整夹下载。存放到 `checkpoints/fpo/`。
- **安全要求**：下载的文件属于不可信数据。只加载 safetensors 与 json，**不得加载 `optimizer.pt` 或其他 pickle 文件**。确需加载 `.pt` 时只能用 `torch.load(..., weights_only=True)`，并在 delivery 中说明原因。所有下载文件的 sha256 记入 `env/checkpoints.sha256`。
- 数据集 `ankile/robomimic-{mh,ph}-square-image`：只有归一化统计或观测预处理确实需要时才下载，从 Hugging Face 下载到 `data/`。FPO 的文档在 MH 与 PH 之间说法不一，请从检查点的 `config.json` 或代码中确认该检查点实际使用的数据集，写入 delivery。

### 3.4 原协议基线评估

- 使用 FPO 自带的评估入口，例如 `eval_checkpoint.py` 的本地路径模式。推理设置取其 Square 微调配置：`sampling_steps 10`、`horizon 16`、`n_action_steps 16`、`zero_sampling True`、加载 EMA 权重、只用 `agentview_image`，共 200 回合，30 个并行环境。
- FPO 文档没有给出、需要你选定的值（评估种子、最大回合步数等）一律取代码默认值，并在 delivery 中写明出处（`文件:行`）。
- **主结果**：上述设置下的成功数/200，附 Wilson 95% 区间。
- **补充结果**，每项各 200 回合：(a) `zero_sampling False`；(b) `n_action_steps 8`。时间紧张时可以只做 (a)。
- 每次评估记录回合数、成功数、平均回合长度、墙钟时间。原始日志存到 `runs/M1/`。
- 只如实报告。**不得**因为结果调整设置、重跑或挑选结果。

### 3.5 可微采样器适配器

新建包 `rmpi_square/`，M1 中只包含 `rmpi_square/fpo_policy.py`，提供以下功能。

- **加载**：复用 FPO 的模型类与观测预处理，不要大段复制第三方代码。使用 EMA 权重，模块处于 eval 模式。
- **`encode(obs) -> cond`**：冻结的视觉编码器加观测预处理，输出条件张量。用 no_grad 计算，结果可缓存。
- **可训练参数 θ**：速度网络中**最后一个输出到动作的线性层**（weight 与 bias）。按 `Docs/response_matched_policy_improvement/sampler_adapter.py` 中 `functional_parameters` 的方式得到平铺向量，报告参数名与参数个数 p。若 FPO 的网络结构中不存在这样一层，停下并报告实际结构，不要自行另选。
- **`sample(theta, cond, xi) -> a_norm`**：纯函数，输出形状为 `[B, H, d_a]`，单位是归一化后的动作，位于反归一化和任何裁剪之前。积分过程必须与 FPO 原生采样逐项一致，包括时间方向、时间网格、步数、初值规则（含 zero_sampling）、中间步骤是否裁剪等。
- **与 `Sampler` 接口兼容**：同时提供 `Docs/response_matched_policy_improvement/sampler_adapter.py` 中 `Sampler` 所需的 `step(theta, state, k)` 形式，使 `full`（全链）与 `local`（固定前缀、只对最后一步求导）都能使用。
- **`ActionView`**：选出实际发送给控制器的时间切片与通道。`h=16` 时为全部 16 步，`d_a` 取实际动作维数。报告 `D = h·d_a` 的值。
- **`to_env(a_norm)`**：复用 FPO 原有的反归一化与保护机制（如裁剪），得到环境动作。

参考实现 `Docs/response_matched_policy_improvement/{sampler_adapter.py, rmpi.py}` 是只读文件。可以 import 它们，或复制其中的小函数到 `rmpi_square/`，但不得修改原文件。

### 3.6 一致性检查

检查写在 `tests/test_m1_adapter.py`（pytest 或 unittest 均可）。使用至少 256 个来自真实环境 rollout 的观测，例如在 3.4 的评估中保存，或者另外采集。除另有说明外，计算精度为 fp32。

1. **零更新一致**：在相同观测与相同初值下，比较 `sample(θ0, cond, ξ)` 与 FPO 原生推理输出的归一化动作，最大绝对误差 ≤ 1e-5。反归一化后的环境动作也要比较。若存在无法消除的非确定性，报告实测值并分析原因。
2. **闭环一致**：固定至少 10 个评估种子，分别用适配器路径和原生路径跑完整回合。逐步动作的最大差 ≤ 1e-4，每个回合的成败相同。若模拟器在相同种子下本身不确定，先报告原生路径重复运行两次之间的差异。
3. **全链 JVP 对照中心差分**：取 3 个随机单位方向 p，按 θ 的尺度归一化，步长 ε ∈ {1e-2, 1e-3, 1e-4} × RMS(θ)。报告相对误差 ‖JVP − FD‖/‖FD‖，要求最佳步长下 ≤ 1e-3。fp32 下达不到时，补报 fp64 的结果。
4. **伴随一致**：取随机的 v 与 p，`<v, J p>` 与 `<Jᵀ v, p>` 的相对误差在 fp64 下 ≤ 1e-5，另报告 fp32 下的数值。
5. **局部 VJP**：固定前缀后，`local` 的 JVP 与中心差分按第 3 条的方式比较。另报告 3 个方向上 ‖J_last p‖/‖J p‖ 的比值。该比值只是诊断量，不设通过标准。
6. **不改原模块**：检查结束后，模型的 state_dict 与加载时逐元素相同。

### 3.7 吞吐与耗时实测

在后台运行并写日志，报告以下数值。

- 30 个并行环境、原生策略推理、含渲染时，每秒环境步数（取至少 2000 个环境步的稳态平均）。另报单环境的每秒环境步数。
- 单次策略推理（B=30，K=10）的用时，以及 `encode` 的用时。
- N=32 个观测、2 个方向的全链 JVP 用时，以及局部 VJP 用时。
- 32 条新轨迹规模的得分重放用时。决策数按平均回合长度 ÷ 16 折算。
- 据此估算单方法、单种子跑 100 万环境步所需时间，分仿真、策略推理、RMPI 额外计算三项列出。再估算两张卡并行时，6 个训练方法 × 3 种子再加冻结评估的总墙钟时间。估算公式写进 delivery。

### 3.8 事实清单

写进 delivery，每条附出处（`文件:行`）：

- 动作维度与每个通道的含义（控制器类型）
- 动作归一化的方式与统计量来源
- 推理时是否裁剪，以及裁剪发生的位置
- 观测键、图像尺寸、观测堆叠步数、本体状态维数
- 视觉编码器的结构，是否使用 EMA
- 速度网络的结构与最终输出层的名字
- 采样时间网格及其方向，`zero_sampling` 的确切含义
- Square 的最大回合步数、成功判定、奖励定义（稀疏还是密集，成功后是否终止）
- 评估种子的生成规则
- 检查点训练时使用的数据集（MH 还是 PH）

## 4. 可改文件与受保护文件

**可以新建或修改**：

- `rmpi_square/**`、`tests/**`、`scripts/m1_*.py`、`env/**`
- `third_party/**`：仅限 clone，以及 3.1 规定的兼容补丁
- `checkpoints/**`、`data/**`、`runs/M1/**`、`tasks/M1_delivery_r*.md`

根目录 `.gitignore` 已由 Claude 按用户要求建好，忽略 `/Docs/PLAN.md`、`/Docs/TEAMFLOW/`、`/third_party/`、`/checkpoints/`、`/data/`、`/runs/`、`__pycache__/`。下载物、日志和第三方代码请放进这些目录。若还有大文件需要忽略，在 delivery 中提出，不要自己改 `.gitignore`。

**受保护**，不得修改、移动或删除：

- `Docs/**`，包括 WORKFLOW、PLAN 以及全部 idea 文档与代码
- `.gitignore`
- `tasks/M1_dispatch.md`
- git 配置（不得改动作者信息）
- `~/.cursor/`、`~/ALICE/` 等仓库外的目录（只读），以及除 `RMPI` 外的所有 conda 环境

**不要执行 `git commit`**，提交由 Claude 完成。

## 5. 耗时规则

- 单条命令预计超过 10 分钟的，例如 200 回合评估和吞吐测试，用 `nohup ... > runs/M1/logs/<name>.log 2>&1 &` 在后台运行，并记录 PID 与完整命令。
- 不计安装，M1 的计算总量预计在 1–2 小时内。若单次 200 回合评估预计超过 1 小时，先停下并报告。

## 6. 验收标准

| 编号 | 内容 |
|---|---|
| A1 | 在 `RMPI` 环境中 import torch、robosuite 及 FPO 评估所需模块成功。`env/requirements-lock.txt`、`env/INSTALL.md`、`env/third_party.lock`、`env/checkpoints.sha256` 齐全 |
| A2 | 3.4 的主结果跑满 200 回合，日志在 `runs/M1/`。delivery 给出成功数/200 与 Wilson 区间 |
| A3 | 3.6 的第 1–6 条全部运行，逐条列出数值，并说明是否满足阈值 |
| A4 | 3.7 的全部数值与耗时估算 |
| A5 | 3.8 的事实清单完整，每条都有出处 |
| A6 | 运行 `tests/test_m1_adapter.py` 退出码为 0 |

- 测试以非零退出码结束，即视为该项验收未通过。需在 delivery 中贴出完整的失败输出并分析原因。**禁止**为了通过测试放宽阈值、跳过检查或改写断言。
- 依赖在 Python 3.12 下不可行时，停止后续步骤，交付已完成的部分和阻塞报告。这属于合法交付。

## 7. 交付格式

写到 `tasks/M1_delivery_r1.md`，包含以下内容：

1. 新建与修改的文件清单，含第三方补丁
2. 运行过的命令，注明 conda 环境、`CUDA_VISIBLE_DEVICES`、`MUJOCO_GL`，每条附输出摘要
3. A1–A6 的逐条结果
4. 事实清单
5. 未完成或存疑的点，包括任何偏离本 spec 的地方及理由

## 8. 本里程碑不做的事

- 不实现任何强化学习算法、评论家或探索噪声，也不选择超参数。
- 不为“改善”基线而改动 FPO 的推理设置。
- 不登录 W&B，不上传任何数据。
- 不修改 `Docs/` 下的任何文件。
