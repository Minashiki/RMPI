# M2 派发：共享训练框架与方法 1、2、4、5、6、7

> 派发对象：Cursor，新开 worker。派发人：Claude。日期：2026-12-20。
> 本文件自包含。所有路径都相对于仓库根目录 `/home/minashiki/RMPI`。

## 0. 背景与已定决策

本项目研究 RMPI（Response-Matched Policy Improvement）。第一批实验在 Robomimic Square（图像观测）上比较 7 个方法。M1 已完成环境、检查点、基线和可微采样器适配器，记录见 `tasks/M1_*.md`。M2 搭建共享的在线训练框架，并实现其中 6 个方法；SFG 放到 M3。

必读文件：

- `Docs/PLAN.md`：决策表和方法清单
- `Docs/response_matched_policy_improvement/README.md` 第 2 节：算法本体
- `Docs/response_matched_policy_improvement/EVIDENCE.md` 第 2、3、5 节：各对照方法的定义
- 参考实现：`Docs/response_matched_policy_improvement/{rmpi.py, matched.py, calibrated.py, policy_update.py}`，以及 `checks/{online_probe.py, rotation_control.py, equal_motion.py}`
- `tasks/M1_review_r2.md` 第 5 节：M1 移交事项

**已定决策（必须遵守）：**

1. 起点为检查点 `trc7rbt0_step_110000`，使用 EMA 权重。生成 K=10 步，动作块长 H=16，全部 16 步都执行（h=16），动作维 d_a=7，D=112。只训练速度网络的动作输出层 `mlp.6`（weight 与 bias，p=114800）。所有方法都只训练这一组参数。
2. **所有动作通道一律加同样的探索噪声**，包括只看正负号的夹爪通道 6。不得按任务写通道掩码、通道权重或分组。夹爪的相关统计只作诊断记录。
3. **超时截断**：
   - 用来更新策略的回报按有限时域计算，到 400 步超时后不 bootstrap；
   - 评论家的 TD 目标在超时时 bootstrap，只有成功才当作终止。
4. **生成器内部噪声 ξ 恒为 0**。原协议的评估使用 `zero_sampling=True`，训练也一律使用 ξ=0，探索只来自外加噪声。
5. 每个方法、每个训练种子的预算是 100 万环境步，暖启动计入预算，评估不计入。训练种子为 0、1、2；开发种子为 100，只在 M3 用于选择超参数。
6. 同一个训练种子下，所有方法共享场景序列和外加白噪声（公共随机数），各自的行为策略决定各自的数据。

## 1. 目标

1. 把 EMA 权重导出为 safetensors，此后不再读取 pickle。
2. 实现可播种的环境、固定场景评估，以及同步轮次的 rollout 采集。
3. 实现回放、两个评论家、价值基线，以及按规定口径计算回报、权重和 TD 目标。
4. 实现方法 1、2、4、5、6、7，配置统一，诊断日志完整。
5. 单元测试、冒烟测试全部通过；用真实规模的计时试跑重新估算 M4 的耗时，并给出并发方案。

## 2. 运行环境

- 只能使用 conda 环境 `RMPI`（`~/anaconda3/envs/RMPI/bin/python`）。**不得安装、升级或卸载任何包。** 如果确实缺包，停下来，在 delivery 中说明。
- 环境变量与 `env/INSTALL.md` 第 7 节相同，另外加 `PYTHONDONTWRITEBYTECODE=1`：

  ```bash
  REPO=$(pwd)
  export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
  export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
  export PYTHONPATH=$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
  ```

- GPU0 上有别的进程，M2 一律使用 GPU1。

## 3. 设计

### 3.1 代码结构（建议）

| 路径 | 内容 |
|---|---|
| `rmpi_square/fpo_policy.py` | 扩展 M1 的适配器，增加从导出的 safetensors 加载 EMA 的路径。M1 的接口保持不变 |
| `rmpi_square/envs.py` | 可播种的向量环境、场景播种、同步轮次 rollout |
| `rmpi_square/data.py` | 每个决策的记录、回放、回报与权重、TD 转移 |
| `rmpi_square/critics.py` | 两个评论家、目标网络、价值基线 |
| `rmpi_square/methods/` | 每个方法一个文件，接口统一：`begin_round()` 固定本轮行为策略，`act()` 给出请求动作，`end_round(tape)` 更新参数 |
| `rmpi_square/eval.py` | 固定场景评估 |
| `rmpi_square/train.py` | 训练入口，用 `--config` 和 `--method` 指定配置与方法，`--seed` 指定种子，`--out` 指定输出目录 |
| `configs/m2_square.yaml` | 正式配置，见 3.10 |
| `configs/m2_smoke.yaml` | 冒烟配置 |
| `scripts/m2_export_ema.py` | 导出 EMA 权重 |
| `scripts/m2_timing_pilot.sh` | 计时试跑 |
| `tests/test_m2_*.py` | 单元测试 |

参考实现 `Docs/response_matched_policy_improvement/*.py` 直接 import 使用，**不得修改，也不要复制后再改**。RMPI 的方向构造、协方差匹配和回报校准必须调用参考实现中的 `rmpi.writer_basis`、`matched.match_covariance`、`calibrated.calibrate` 或 `policy_update.prepare_block` / `Block.finish`，保证与已审查的算法逐字一致。如果确实需要参考实现没有提供的功能，在自己的代码中包装，并在 delivery 中说明。

### 3.2 EMA 导出（M1 移交 R1-4）

- `scripts/m2_export_ema.py`：
  - 用 M1 的加载方式（`torch.load(..., weights_only=True)`）读取 `optimizer.pt` 中的 EMA；
  - 把整个策略的 state_dict（含归一化统计量）存为 `checkpoints/fpo/trc7rbt0_step_110000_ema/model.safetensors`，并复制同目录下的 `config.json`；
  - sha256 记入新文件 `env/ema_export.sha256`。
- 加载器新增 `load_square_policy(..., source="ema_safetensors")`，并作为 M2 的默认加载方式。测试要求：与 M1 的加载结果相比，35 个张量逐元素差为 0.0。

### 3.3 环境、播种与场景（M1 移交 R1-3、N4、R1-6）

- 在本项目代码中提供可播种的环境，**不得修改第三方源码**。场景由场景种子决定，做法二选一：
  - 每个场景新建环境，在 `robosuite.make` 中传入 `seed`；
  - 复用已有环境时，原地恢复 `env.rng.bit_generator.state`，同时保证 `placement_initializer` 使用的也是这个 rng 对象。

  不得直接给 `env.rng` 赋一个新对象（见 M1 复核 N4）。
- **场景种子的来源**：
  - 训练场景种子：由 `(训练种子, 轮次, 环境序号)` 确定性导出；
  - 评估场景：固定为 200 个种子，取 `10_000_000 + k`（k = 0…199），与训练场景不重叠，所有方法和所有种子共用这一列表。
- **同步轮次**：每一轮，每个并行环境恰好跑一个完整回合，所有环境在轮次开始时一起重置；先结束的环境等其他环境结束，空闲期间不开新回合。这样可以避开 M1 实测的“环境失去同步后，每次重置卡住全部环境”的问题。每轮新回合数 n 必须是并行环境数的整数倍。多于并行环境数时分几波进行，同一轮内各波的策略、方向和协方差都不变。
- **向量环境的终止观测**：向量环境使用 `SAME_STEP` 自动重置时，`done` 那一步返回的观测已经是新回合的观测，不能当作旧回合的下一状态。旧回合的末态必须从 info 中取得。如果同步轮次的实现绕开了自动重置，在 delivery 中说明是怎么做的。

### 3.4 Rollout 与逐决策记录

每 16 个环境步做一次决策，即一个动作块。每个决策记录以下内容：

- 回合编号、决策序号、本回合在此之前已经过的环境步数 T_t；
- 策略条件特征。可以只存原始观测（图像用 uint8），使用时现场编码；也可以缓存编码后的特征，在 delivery 中报告内存占用；
- 加噪前的干净均值 `base`，单位为归一化动作，形状 [16, 7]；
- 外加白噪声 `eps` [16, 7]；ES 方法改为记录本回合的参数扰动 `z`；
- 请求动作 `u = base + σ · law.inject(eps)`，取反归一化和任何裁剪之前的值。公式与 `Block.request` 相同，但 `eps` 必须取自 3.11 的 `eps_bank`，不得调用 `Block.request` 内部的随机数；
- 实际执行的步数 ℓ_t ∈ {1, …, 16}，块内每步的奖励；
- 本块是否因成功而终止、回合是否在本块结束时超时；
- 下一个决策点的观测（回合结束时用真实末态观测）。

**动作块中途终止**（M1 移交 N2）：95% 的成功回合在动作块中途结束。对这样的块，必须保留当初采出的**完整 16 步** `base` 与 `eps`，**禁止**按实际执行步数把未执行部分的 `eps` 或得分置零。

### 3.5 回报、权重与 TD 目标

折扣 γ 取自配置，默认 0.995。

- 块内折扣奖励：`r^(ℓ)_t = Σ_{k<ℓ_t} γ^k r_{T_t+k}`。
- 演员使用的回报：`G_t = r^(ℓ)_t + γ^{ℓ_t} G_{t+1}`，回合最后一个块的 `G_{t+1} = 0`，无论是成功还是超时。可以直接调用 `policy_update.returns_and_weights`。
- 权重：`w_t = γ^{T_t}`。
- 评论家的半马尔可夫 TD 目标：`y = r^(ℓ)_t + γ^{ℓ_t} (1 − success_t) min_j Q̄_j(o', u')`。
  - 成功时终止，不 bootstrap；超时时 bootstrap（已定决策 3）。
  - o' 是下一个决策点的观测。超时情况下 o' 是第 400 步之后的真实末态观测。
  - `u' = f_{θ_b}(o', ξ=0)`，即本轮开始时策略的干净动作。

### 3.6 评论家与价值基线

- **两个评论家 Q1、Q2**，独立初始化。
  - 输入：策略条件特征加请求动作 u（展平成 112 维的归一化值）。不输入时间。
  - 网络：MLP 3×512，带 LayerNorm。
  - 每次更新时，两个评论家各自从回放中独立有放回抽样（自助法）。
  - 目标网络按指数滑动平均更新，τ = 0.005。
- **价值基线 V**：输入为策略条件特征加已过时间比例 `T_t/400`，用均方误差回归 MC 回报 G_t。它只作为与当前外加噪声无关的基线，不进入方向构造。
- **训练时机**：第 b 轮开始时，只用第 b 轮之前的全部数据训练。评论家和 V 跨轮持续训练，不重新初始化。训练完成后，本轮内冻结。
- **默认训练量**：
  - 暖启动后第一次：评论家与 V 各 2000 步；
  - 之后每轮：各 500 步；
  - batch 256，Adam，学习率 3e-4。
- **数据范围**：只在需要的方法中训练。方法 2 只训练 V；方法 4、5、6、7 训练 Q1、Q2 和 V。暖启动数据所有方法相同。

### 3.7 方法定义

所有方法使用同一个起点、同一个暖启动、同一个每轮回合数 n、同一套回报和基线，以及同一个评估协议。

**暖启动**：开始时用 θ0 加各向同性噪声 `σ eps` 采集 `warmup_rounds` 轮（默认 3 轮 × n），计入预算。冻结方法不需要暖启动。

| 编号 | 名称 | 方向 P | 探索 | 更新 | 参考 |
|---|---|---|---|---|---|
| 1 | `frozen` | 无 | 无 | 不更新，只评估 θ0 | |
| 2 | `fullchain_pg` | 无（不用评论家） | 各向同性 `σ eps` | 见下文 | `online_probe.py` 中的 `score` 分支 |
| 4 | `rmpi_iso` | RMPI 的两次构造 | 各向同性，C = I | `calibrate`，`inverse_root=None`，`replay_gram=H0` | `online_probe.py` 中的 `replay_rmpi` |
| 5 | `rmpi_shared` | 同 7 | 共享时间噪声，见下文 | 同 7，只把 C 换掉 | `rotation_control.py` 中的 `shared` |
| 6 | `es_lowdim` | 同 7 | 参数扰动，见下文 | 见下文 | `equal_motion.py` 中的 `es_trial` |
| 7 | `rmpi` | RMPI 的两次构造 | 响应匹配，`match_covariance` | `Block.finish` | `online_probe.py` 中的 `replay_matched_rmpi` |

**RMPI 的方向构造（方法 4、5、6、7 共用）**，每轮开始、评论家训练完之后进行：

1. 从回放中均匀抽取 N=32 个旧观测，ξ=0。
2. 用 M1 适配器的 `make_sampler(cond, xi=0)` 得到全链映射 `full` 和固定前缀映射 `local`；评论家闭包返回两个评论家在动作上的打分 [2, N]。构造 `Batch`。
3. 调用 `policy_update.prepare_block(θ, old_batch, Settings(...))`，得到方向 P、度量 H0、匹配协方差和动作 RMS 上限。
4. `prepare_block` 返回无方向时，本轮跳过更新，但照常采集数据。方法 4、5、6 的 P 和 H0 取自同一个 `prepare_block`，只替换探索方式和更新方式。

**方法 4：`rmpi_iso`**。用 `Block(theta, directions, metric, Law(I, I, 1.0), settings, shape)` 替换 `prepare_block` 返回的 law，其余不变，调用 `Block.finish`。

**方法 5：`rmpi_shared`**。令 Π_const = kron(ones(16,16)/16, I_7)，按时间在前、通道在后的展平顺序排列，与 `base.flatten(1)` 一致。则

- `C = f·I + (1−f)·h·Π_const`，其中 f = 0.25，h = 16；
- `root = sqrt(f + (1−f)h)·Π_const + sqrt(f)·(I − Π_const)`；
- `inverse` 为 root 的逆。

测试要求：`tr(C) = D`，`root @ inverse = I`。用它替换 law，其余与方法 7 相同。

**方法 6：`es_lowdim`**（低维参数空间 ES）。设 H0 = L Lᵀ。

1. **扰动方向与尺度**：`U = P L^{-ᵀ}`（p×r）。`σ_ES = σ / sqrt(mean_rows ‖R L^{-ᵀ}‖²)`，其中 R 是 `writer_basis` 返回的 [N·D, r] 矩阵。这样旧批次上预测的动作扰动 RMS 等于 σ，与其他方法的每决策外加噪声能量相同。
2. **采集**：本轮第 e 个回合使用 `θ_e = θ + σ_ES U z_e`，`z_e ~ N(0, I_r)` 取自公共随机数，**整个回合内固定**。执行干净动作 `f_{θ_e}(o, 0)`，不加动作噪声。
3. **梯度估计**：`g = (1/n) Σ_e (G_{e,0} − V(o_{e,0}, 0)) z_e / σ_ES`。
4. **步长**：`V' = Σ_e ‖g_e − g‖² / (n(n−1))`，`Δx = σ_ES · g · sqrt(2κ / (‖g‖² + V'))`，`Δθ = U Δx`。这样参数扰动分布平移后的 KL 不超过 κ，与 `calibrate` 的步长公式在 ES 坐标下等价。
5. **筛选**：用与其他方法相同的参数 RMS 上限和动作 RMS 上限确定初始缩放 s。动作 RMS 按本轮新观测上的线性化位移计算。再最多减半 3 次，接受第一个在本轮新观测上实际动作 RMS 位移不超过上限的 s。ES 没有高斯得分的替代量，不做 `actual ≥ 0.5·pred` 检查。
6. **跳过**：g = 0（本轮所有回报相同）时跳过更新。

**方法 2：`fullchain_pg`**。

1. 用各向同性探索采集本轮数据，构造 `Tape`（`full`、`base`、`eps`、`advantage = G_t − V`、`weight = w_t`、`episode`）。
2. `g = vjp(tape.full, θ, Y)`，其中 `Y_t = w_t · A_t · eps_t / (σ · n_episodes)`。
3. `p = g/‖g‖`。调用 `calibrate(θ, [p], tape, σ, inverse_root=None, replay_gram=None, action_rms_cap=同上, ...)`，其余设置相同。

**方法 4、5、7 的 Tape**：`full` 是本轮全部新决策的观测（ξ=0）上的全链映射；`base`、`eps` 保留完整的 16 步；`advantage = G_t − V(o_t, T_t/400)`；`weight = w_t`；`episode` 为 int64 张量，放在演员所在设备上。

### 3.8 评估协议（M1 移交 R1-2）

- 固定使用 200 个评估场景（3.3）。干净策略：ξ=0，不加外部噪声。每个场景都跑到结束，按同步轮次分波进行。报告成功数/200 与 Wilson 区间。
- **评估时机**：训练前，即环境步 0；之后累计训练环境步（含暖启动）每跨过一个 50,000 的整数倍，就在该轮结束后评估一次；最后在训练结束时再评估一次。记录每次评估的实际步数位置。冻结方法只评估 θ0 两次，用来验证结果确定。
- **主指标**：成功率–环境步曲线的面积除以总预算，按梯形积分，在实际步数位置上计算。另报最终成功率和训练期在线成功率。

### 3.9 诊断与日志

每轮写一行 `metrics.jsonl`，至少包括：

- 轮次、累计环境步、本轮回合数、成功数、平均回合长度；
- 更新结果：`Block.finish` 或 `calibrate` 返回的 `reason`、`scale`、`kl`、`action_rms`、`first_derivative`、`snr_proxy`、`calls`；ES 记录对应的量；
- 参数变化的 RMS、`law.trace_ratio`；
- 方向诊断：P 中每个方向的 ‖J_last p‖/‖J p‖ 及两者的余弦；
- 动作诊断（M1 移交 N1）：
  - OSC 越界率：已执行的步中，通道 0–5 任一 |环境动作| > 1 的比例；
  - 夹爪符号翻转率：已执行的步中，通道 6 加噪后与干净动作反归一化后符号不同的比例；
  - 得分能量；
- 耗时分项：仿真、策略推理、评论家与 V 训练、方向构造、更新、评估，并记录 GPU 显存峰值。

每次评估写一行 `eval.jsonl`。启动时保存完整解析后的配置 `config.json` 和 git commit 哈希。每次评估时保存一次 θ（`.safetensors`）。

### 3.10 默认超参数（`configs/m2_square.yaml`）

以下是 M2 的默认值，其中 σ、n、κ 等在 M3 用开发种子选定。**所有方法共用同一份配置**，方法专属的项只有 3.7 中写明的那些。

| 项 | 默认值 |
|---|---|
| σ / 下限 f / 阻尼 λ / κ / 参数 RMS 上限 / 回溯次数 | 0.07 / 0.25 / 0.01 / 0.12 / 0.01 / 3 |
| 动作 RMS 上限 | σ·sqrt(2κ/D) |
| N（旧观测数）/ 最多方向数 | 32 / 2 |
| 并行环境数 / 每轮回合数 n | 30 / 30 |
| 暖启动轮数 | 3 |
| γ | 0.995 |
| 评论家与 V | 见 3.6 |
| 评估 | 200 个固定场景，每 50,000 环境步一次 |
| 总预算 | 1,000,000 环境步（含暖启动） |

### 3.11 公共随机数

以下各项都由 `(训练种子, 轮次, 环境序号)` 确定性导出，与方法无关：

- 训练场景种子；
- 白噪声库 `eps_bank`，形状 [25, 16, 7]，每个回合最多 25 个决策；
- ES 的 `z_bank`，形状 [2]，取前 r 个分量。

必须保证决策顺序、回合提前结束等因素不改变其他环境或其他轮次拿到的随机数。评论家初始化、回放抽样等由训练种子单独决定。

## 4. 测试

### 4.1 单元测试（`tests/test_m2_*.py`）

1. **EMA**：从导出的 safetensors 加载，与 M1 加载结果逐元素差为 0.0；sha256 与 `env/ema_export.sha256` 一致。
2. **播种**：
   - 新建环境和复用环境（原地恢复状态）两种方式下，同一场景种子的首帧状态与图像差都为 0.0；
   - 在向量环境中，两次运行同一组场景种子得到相同的首帧；
   - 原生路径本身不可重复时，测试直接失败，不得改用其他断言（M1 移交 R1-6）。
3. **回报与 TD**：用人工构造的回合覆盖以下三种情形，逐项核对 `r^(ℓ)`、G_t、w_t、TD 目标是否 bootstrap，以及末态观测是否取自真实末态：
   - 第 k 步（k<16）成功终止；
   - 400 步超时；
   - 两种情形在同一批中混合出现。
4. **中途终止的块**：tape 中保留完整的 16 步 `eps` 与 `base`；`Block.finish` 的重放检查通过。
5. **共享时间噪声**：`tr(C) = 112`，`root @ inverse = I`，Π_const 的展平顺序与 `base.flatten(1)` 一致。
6. **ES**：
   - σ_ES 使旧批次上预测的动作扰动 RMS 与 σ 的相对误差在 1% 以内；
   - z 在回合内固定；
   - 步长满足参数扰动 KL ≤ κ。
7. **全链策略梯度**：多决策、多回合时，g 与对 `Σ_t w_t A_t log N(u_t; f_θ, σ²I)` 自动求导的结果一致，相对误差 ≤ 1e-5（fp64）。
8. **公共随机数**：两个不同方法在同一种子同一轮中，同一环境拿到相同的场景种子和 `eps_bank`，与回合长度无关。
9. **适配器回归**（M1 移交 N5）：从完整回合中均匀抽取至少 128 个观测，`Sampler.full(θ0)` 与原生输出逐位一致；非零 ξ 情形也要覆盖。
10. **评估确定性**：同一 θ 在 30 个固定场景上评估两次，每个场景的成败和长度都相同。

另外运行：

- **参考实现自检**：`python -B -m unittest discover -s checks -p 'test_*.py'`，在 `Docs/response_matched_policy_improvement` 目录下运行，按 EVIDENCE §6 设置 `PYTHONPATH`。
- **M1 回归**：`tests/test_m1_adapter.py`。**只允许**把它的结果输出路径改为可配置，默认写到 `runs/M2/regression/`，因为 `runs/M1/` 是已完成里程碑的只读目录。其余逻辑不得修改。

### 4.2 冒烟测试（`configs/m2_smoke.yaml`）

- 配置：4 个并行环境，n=4，暖启动 1 轮，训练 2 轮；评论家与 V 各 20 步；在 8 个评估场景上评估开头和结尾。
- 6 个方法各跑一次，输出写到 `runs/M2/smoke/<方法>/`。
- 要求：退出码为 0，`metrics.jsonl` 与 `eval.jsonl` 字段齐全。报告每个方法的更新结果（`reason` 等）。小样本下“no signal”属于正常现象，不算失败。

### 4.3 计时试跑（`scripts/m2_timing_pilot.sh`）

- 用正式配置运行 `rmpi`、`es_lowdim`、`fullchain_pg` 三个方法，种子为 100：暖启动 3 轮，再训练 3 轮，最后做一次 200 场景评估。
- 在后台运行，日志写到 `runs/M2/timing/`。
- 再测量 2、4、6 个作业同时运行（各 30 个环境，分在两张卡上）时单个作业的速度下降情况。每个并发组合只需跑约 2 轮。
- 据此给出 M4 的估算：18 个作业（6 个方法 × 3 种子）每个 100 万步，加上 SFG 的 3 个作业（按方法 7 的耗时乘一个系数，在 delivery 中说明取值依据），再加上评估。分别列出在推荐并发数下的总墙钟时间，并写出公式。

## 5. 可改文件与受保护文件

**可以新建或修改**：

- `rmpi_square/**`（M1 的接口必须保持兼容）、`configs/**`、`scripts/m2_*`
- `tests/test_m2_*.py`；`tests/test_m1_adapter.py` 只能改输出路径
- `env/ema_export.sha256`
- `checkpoints/fpo/trc7rbt0_step_110000_ema/**`
- `runs/M2/**`
- `tasks/M2_delivery_r*.md`

**受保护**，不得修改、移动或删除：

- `Docs/**`，包括 PLAN、WORKFLOW 和参考实现
- `.gitignore`
- `env/` 下除 `ema_export.sha256` 以外的已有文件
- `tasks/` 下的其他文件，包括 `tasks/M2_dispatch.md` 和 M1 的全部记录
- `runs/M1/**`（只读）
- `third_party/**`、`checkpoints/fpo/downloaded_checkpoints/**`
- git 配置

**不要执行 `git commit`**，提交由 Claude 完成。

## 6. 耗时规则

- 预计超过 10 分钟的命令用 `nohup ... > runs/M2/logs/<name>.log 2>&1 &` 在后台运行，并记录 PID 与完整命令。
- 冒烟与计时试跑的计算总量预计在 1.5 小时以内。若明显超出，先停下并报告。
- **不要**启动 100 万步的正式训练。

## 7. 验收标准

| 编号 | 内容 |
|---|---|
| B1 | EMA 导出完成，sha256 已记录，单元测试 1 通过 |
| B2 | `tests/test_m2_*.py` 全部通过，退出码为 0 |
| B3 | 参考实现自检与 M1 回归测试都通过，退出码为 0 |
| B4 | 6 个方法的冒烟测试退出码都为 0，日志字段齐全 |
| B5 | 计时试跑完成，给出 M4 耗时估算与并发方案 |
| B6 | 参考实现没有被修改，算法核心都调用 3.1 中列出的函数 |
| B7 | delivery 中写明所有偏离本说明的地方及理由 |

- 测试以非零退出码结束，即视为该项验收未通过。必须贴出完整的失败输出并分析原因。**禁止**放宽阈值、跳过检查或改写断言。
- `Block.finish` 的重放检查（`allclose`，atol 2e-6）若因批大小不同引起的数值差异而失败，报告实测误差，不得修改参考实现，也不得放宽容差。

## 8. 交付格式

写到 `tasks/M2_delivery_r1.md`：

1. 新建与修改的文件清单
2. 运行过的命令（注明环境变量），每条附输出摘要
3. B1–B7 的逐条结果
4. 3.6、3.9 中由你选定的实现细节，例如特征缓存方式、内存占用、同步轮次的实现方式
5. 冒烟测试中各方法的更新统计表
6. M4 耗时估算与并发方案，附公式
7. 未完成或存疑的点，以及所有偏离本说明的地方

## 9. 本里程碑不做的事

- 不实现 SFG，那是 M3 的内容。
- 不选择 σ、n、κ 等超参数，那是 M3 的内容。
- 不跑正式实验，不调整任何参考实现。
- 不加入任何针对任务的通道处理。
