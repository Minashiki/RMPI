# M3 复核 r1

> 复核人：Antigravity。日期：2026-12-21。
> 复核对象：`tasks/M3_review_r1.md`（对 `tasks/M3_delivery_r1.md` 及相对基线提交 `e6e6e4b` 改动的首轮审查）。
> 核对范围：`tasks/M3_dispatch.md`、三次续做指令（`M3_resume_msg{,2,3}.md`）、源码与测试、只读产物 `runs/M3/` 与 `/tmp/rmpi_review_M3/`。所有独立实测脚本与日志均置于 `/tmp/rmpi_recheck_M3/`，仅使用 GPU1，未改动除本文件外的任何仓库文件。

---

## 1. 逐条意见

### 1.1 对 R1-1 至 R1-5 的意见

#### R1-1：SFG 的 `action_rms`、`kl` 恒为 0
- **意见**：**部分同意**（同意缺陷定性与修复必要性，对 `action_rms` 的计算口径补充修正意见）。
- **理由与证据**：
  - **事实**：`rmpi_square/methods/sfg.py:153-163` 确实写死 `kl=0.0, action_rms=0.0, first_derivative=0.0, snr_proxy=0.0`；实查 `runs/M3/smoke/sfg/metrics.jsonl` 第 3–4 行，两轮训练 `action_rms` 均为 `0.0`，而其余方法均记录真实每轮动作 RMS（如 `rmpi` 为 `0.003217 / 0.003209`，`es_lowdim` 为 `0.003217 / 0.003207`）。审查中关于上限折算的算术核对无误：RMPI 每轮上限 `0.07 * sqrt(2 * 0.12 / 112) * sqrt(112) = 0.03429`（整块 L2），SFG 每轮最多 30 次提交 × `δ=0.01`，方向一致时整块 L2 上限为 `0.30`。
  - **口径补充（事实 + 推测）**：方法 2、4、5、6、7 的 `action_rms` 均在**本轮新采集的决策观测**上计算（`Docs/response_matched_policy_improvement/calibrated.py:133`、`rmpi_square/methods/es_lowdim.py:141`），按逐元素 RMS `sqrt(mean((f_{θ_after} - f_{θ_before})^2))`。审查建议 SFG 用固定的暖启动探针集计算 `action_rms`；推测在 100 万步后期策略访问的状态分布会偏离暖启动状态，从而导致 SFG 与其他方法的 `action_rms` 状态分布口径不一致。建议：
    1. 将 `action_rms` 改为在**本轮采集的决策观测**上计算 `rms(f_{θ_after}(o) - f_{θ_before}(o))`（`f_{θ_before}(o)` 已作为 `dec.base` 缓存，仅需额外 1 次前向推理，约 600 条观测耗时 <0.1 s，相对每轮 335 s 可忽略），使 7 个方法口径严格一致；
    2. 同时可零额外开销附记 `probe_action_rms = rms(probe_actions_after - probe_actions_before)`（`self.probe_actions` 在每轮前后已缓存），便于和 `commit_d_committed` 对照；
    3. 同意将 `kl`、`first_derivative`、`snr_proxy` 记为 `None`；另提示 `v_loss`、`calls`（SFG 记的是提交次数而非回溯前向次数）、`scale`（SFG 记的是 `commit_alpha_mean`）在 SFG 与其他方法间语义不同，M4 汇总脚本应按字段明确区分。

#### R1-2：没有测 SFG 与其他作业同卡的减速
- **意见**：**同意**。
- **理由与证据**：
  - **事实**：`tasks/M3_dispatch.md:196` 明确要求“并发方案要写明每卡作业数，以及 SFG 与其他方法同卡时的相互减速”；`tasks/M3_delivery_r1.md:187` 仅写“双 SFG 同卡未实测。保守按每卡 1 个 SFG”，未测 SFG + `rmpi` 与 SFG + SFG。
  - **事实**：实测本机 `nvidia-smi` 为 2× RTX 4090（24564 MiB），GPU0 当前显示进程占 879 MiB（可用 23202 MiB），GPU1 可用 24046 MiB。按交付数据 SFG 整卡约 10.7 GiB、非 SFG 约 9.4 GiB，同卡双作业显存接近 20.1–21.4 GiB（在 GPU0 上余量仅 ~1.8–3.1 GiB），必须在 GPU1 上实测两种组合的减速和峰值整卡显存，才能敲定开发运行第二阶段与 M4 的并发方案。

#### R1-3：开发命令要改成排队执行
- **意见**：**同意**（并建议同步解决 CPU 线程数与脚本副作用）。
- **理由与证据**：
  - **事实**：实读 `scripts/m3_dev_commands.sh:40-66` 与 `runs/M3/logs/dev_commands_phase1.txt`，确认打印的是 15 条独立 `tmux new-session` 命令且按 `idx % 2` 交替分配 GPU0/1，全部粘贴会在每卡同时拉起 7–8 个作业导致显存溢出。
  - **事实**：实测 `tmux new-session -d -s m3_recheck_0.035_test "sleep 5"` 后执行 `tmux list-sessions -F '#{session_name}'`，输出为 `m3_recheck_0_035_test`（小数点被 tmux 静默替换为下划线），证实审查结论。
  - **补充**：新排队脚本除落实审查所列 5 条要求外，建议：① 对非 SFG 作业一并导出 `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`（见新发现 N5）；② “只打印命令”的模式不要像 `m3_dev_commands.sh:9-23` 那样顺带 `mkdir` 和重写 `configs/m3_dev/*.yaml`。

#### R1-4：选择脚本不检查输入
- **意见**：**同意**，且实测发现两处比审查所述更严重的缺陷（见新发现 N3、N4）。
- **理由与证据**：
  - **事实**：实读 `scripts/m3_select.py:19-78`，确认只读取 `summary.json` 的 `auc`，完全不核对 `method`、`seed`、`sigma`、`sfg_actor_lr`、`eval_set`、`end_steps`。实读 `rmpi_square/train.py:242-246`，确认启动时只删 `metrics.jsonl` 与 `eval.jsonl`，不删旧 `summary.json`（也不删旧 `theta_step_*.safetensors`，见 N4）。
  - **补充实测（事实）**：除审查所列检查项外，选择脚本必须补充：① `math.isfinite(auc)` 校验（否则 `NaN` 会被静默选为赢家，见 N3）；② 浮点边界容差（如 `0.57 - 0.56 < 0.01`，见 N3）；③ 核对 `config.json` 中 `action_rms_aim == 0.99`、`eval_scenes == 200`、`eval_every_steps == 50000`、`budget_steps == 1000000`，以及第二阶段的 `sfg_updates_per_step == 1.0`、`sfg_delta == 0.01`。

#### R1-5：CPU 线程数的设置位置
- **意见**：**同意**。
- **理由与证据**：
  - **事实**：`torch.set_num_threads(4)` 位于 `rmpi_square/sfg.py:22` 的 `disable_low_precision()` 函数内，函数名与作用不符；将其挪至 `SFGMethod.__init__` 或独立函数更清晰（同时须处理 `disable_low_precision()` 引发的阻塞缺陷 N1）。

---

### 1.2 对审查 §2 各项判断的意见

#### 1) SFG 的目标值、actor 损失、最后一步反传、投影、提交、更新次数是否符合派发第 3 节
- **意见**：**部分同意**——算法公式与训练循环主体符合派发 §3.1–3.5，但**反对审查 §0“没有发现会改变训练结果的错误”的判断**（因 N1 实际改变了 SFG 的视觉编码、起点评估与暖启动轨迹），且 `project_proposal` 缺少非有限值保护（N2）。
- **理由与证据（事实）**：
  - 对照源码 `rmpi_square/sfg.py`、`rmpi_square/sfg_critics.py`、`rmpi_square/methods/sfg.py`、`rmpi_square/train.py`：
    - 可训练参数仅 `mlp.6`（`p=114800`）；评论家为 10 头 4×512 LayerNorm+ReLU MLP（`sfg_critics.py:21-79`），AdamW lr `3e-4`、wd `1e-5`、梯度裁剪 `1000.0`、Polyak `τ=0.05`、每次重抽 2 个目标头取最小；TD 目标 `r^(ℓ) + γ^ℓ (1-success) min Q̄_j(o′, u′)`（`sfg.py:148-156`），成功终止、超时 bootstrap、`γ=0.995`、动作输入用加噪请求 `replay.requests()`，`u′` 用提案参数 `theta_tilde` 在 `next_features()` 上以 `ξ=0` 采样；
    - 演员更新用 `truncated_sample`（`sfg.py:30-35`，前 9 步 `no_grad`+`detach`、最后一步带梯度），损失 `L = -mean(q / sg(mean|q|))`（`sfg.py:141-145`），每次重抽 2 个在线头取最小，Adam 梯度裁剪 `1.0`；
    - 提交使用固定暖启动探针集（无放回 256 行，种子 `seed*1_000_003+404`），整块 112 维 L2 距离 `sqrt(mean_rows ||f_{θ′}-f_θ||^2)`，`δ=0.01`，先 8 次比例迭代、再 log 空间 24 次二分、最后 fallback；提交后 `theta_tilde.copy_(committed)` 原地同步，保留 `actor_opt` 状态；
    - 更新次数：暖启动后 `after_warmup` 执行 `W = warmup_env_steps` 次评论家更新（`train.py:357-360`、`methods/sfg.py:85-98`）；每训练轮按环境序号逐回合交替做 `U·ℓ_e` 次评论家与演员更新并提交 1 次（`methods/sfg.py:124-150`），`U=1.0` 时严格等于 `ℓ_e`；
    - 独立复跑验证：参考自检 32 项通过（2.621 s），`tests/test_m3_{aim,evalset,sfg}.py` 15 项通过（5.518 s），`tests/test_m2_core.py` 11 项通过（34.246 s），`runs/M1/consistency.json` 与 `runs/M3/regression/consistency.json` 的 `diff` 为空（完全一致）。
  - 但以下两处改变了结果或存在运行风险：① `SFGMethod.__init__` 调用 `disable_low_precision()` 关闭全局 `cudnn.allow_tf32`，导致 SFG 的视觉编码器输出与其他 6 个方法不同，直接改变起点评估与暖启动轨迹（详见新发现 N1）；② `project_proposal` 未检查 `NaN/Inf`，且在 `d(1e-12) > δ` 时提交 `1e-12` 而非满足 `d ≤ δ` 的 `0.0`（详见新发现 N2）。

#### 2) 审查 §2.2 把单精度下 critic 参数差异（`2.3e-3`）归因于舍入是否成立
- **意见**：**同意，判断成立**。
- **理由与证据（事实）**：
  - 编写独立对照脚本 `/tmp/rmpi_recheck_M3/check_all.py` 与 `/tmp/rmpi_recheck_M3/verify_deep.py` 在真实 `obs_rollout.npz` 特征上做控制变量实验（相同初始权重、相同采样索引与子集 `J`，运行 5 步）：
    - `fp64` 下 `FusedEnsemble`（`einsum` + 手写 LayerNorm）vs 逐头循环（`F.linear` + `F.layer_norm`）5 步 AdamW 后权重最大绝对差：**`5.965e-14`**（数学公式完全一致）；
    - `fp32` 下同一 `FusedEnsemble` 仅切换 `fused=True` vs `fused=False`：5 步最大绝对差 **`5.420e-07`**；
    - `fp32` 下改用 **SGD（`lr=3e-4`）** 跑 5 步，`einsum` vs 逐头循环最大绝对差仅 **`1.760e-07`**；
    - `fp32` 下用 **AdamW（`lr=3e-4`）** 跑 5 步，不仅 `einsum(fp32)` vs `loop(fp32)` 差 `2.062e-03`，而且 **`einsum(fp32)` vs 自身 `einsum(fp64)` 也差 `1.746e-03`**、**`loop(fp32)` vs 自身 `loop(fp64)` 也差 `2.060e-03`**；
    - 剖析第 0 步梯度差异：`layer 0–3` 梯度相对差 `4.36e-4–5.67e-4`，仅 **`0.002%–0.006%`** 的权重（如 `layer 0` 中 `3373 / 53,703,680`）在近零梯度处变号（`max|g|@flip ≈ 3.96e-5`）；由于 Adam 单步更新近似 `-lr * g / (|g| + 1e-8)`，极少数变号权重单步即产生 `2 * lr = 6.00e-4` 差异，5 步累积即达 `~2e-3`；而第 0 步 Adam 更新差的中位数为 `0.00e+00`，99.9 分位仅 `1.14e-06`（`layer 1–3` 为 `9.13e-8–2.60e-7`）。
  - 这直接证明该 `~2e-3` 差异是 `fp32` 归约/ReLU 边界舍入经 Adam 自适应分母在极少数近零梯度权重上放大的结果，而非公式或实现差异。

#### 3) 提速改动（主机取行、fused 优化器、冻结 critic 权重梯度）是否改变了计算结果
- **意见**：**同意**三项提速改动均不改变计算结果。
- **理由与证据（事实）**：
  - 独立复跑 `tests/test_m3_sfg.py`（日志 `/tmp/rmpi_recheck_M3/test_m3.log`）并结合代码检查：
    1. **主机固定内存取行（`PinnedRowGather`）**：循环 4 块 pinned buffer 并在覆盖前 `Event.synchronize()`（`sfg.py:211-223`），按 `(data_ptr, shape, strides)` 缓存主机视图并在表扩容时重建；单测验证多批复用、扩容后、以及 256/128 交替取行均与旧路径逐位一致（`tobytes()` 相等）；critic 与 actor 使用独立实例，交替取行不重新分配缓冲。
    2. **fused 优化器**：实测 5 步 `SFGCriticEnsemble` 下 `fused=True` vs `fused=False` 最大权重差 `5.420e-07`；`test_old_and_new_update_paths` 实测 4 步 critic / target / actor 最大差 `1.112e-06 / 1.465e-07 / 1.490e-08`，属舍入级。
    3. **冻结 critic 权重梯度**：`methods/sfg.py:244-262` 在 `try/finally` 内临时置 `requires_grad_(False)` 并恢复；实测演员梯度与未冻结路径最大绝对差 `0.000e+00`，且 critic 参数 `.grad` 保持 `None`。
  - 注：主机取行缓存 `_slots` 持有旧表引用的内存峰值问题单列于新发现 N5，不影响计算结果。

#### 4) 瞄准系数是否只影响方法 2、4、5、6、7 的初始步长，`calibrated.py` 的 diff 是否只有规定的改动
- **意见**：**同意**。
- **理由与证据（事实）**：
  - 实查 `git diff e6e6e4b -- Docs/response_matched_policy_improvement/calibrated.py`：仅在第 78 行新增关键字参数 `action_rms_aim: float = 1.0`，在第 127 行改为 `initial = min(initial, action_rms_aim * action_rms_cap / max(linear_rms, 1e-20))`；上限检查（第 141 行）未动，无其他字符变动；参考自检 32 项全过。
  - 逐一核对 7 个方法：
    - 方法 1（`frozen`）、方法 3（`sfg`）：不读取也不调用 `action_rms_aim`；
    - 方法 2（`fullchain_pg.py:83`）：直接透传 `action_rms_aim` 给 `calibrate`；
    - 方法 4/5/7（`rmpi_family.py:122` -> `common.py:51-56`）：经 `finish_block` 在 `aim != 1.0` 时临时包装 `policy_update.calibrate` 注入该参数，且 `try/finally` 确保异常时恢复（已在 `/tmp/rmpi_recheck_M3/verify_deep.py` 中实测通过：常规与异常路径均恢复原函数，且 `aim=1.0` 拒、`aim=0.99` 一次接受）；
    - 方法 6（`es_lowdim.py:129-134`）：仅初始步长乘以 `action_rms_aim`，第 144 行上限检查未改。
  - 实测 `tests/test_m3_aim.py` 中的 `_overshoot_problem(0.1)` 实际超限率为 `0.1047%`（符合派发“约 0.1%”要求）；冒烟 `runs/M3/smoke/{rmpi,es_lowdim}/metrics.jsonl` 显示 `rmpi` 两轮 `action_rms = 0.003217 / 0.003209`（`calls=1`）、`es_lowdim` 两轮 `action_rms = 0.003217 / 0.003207`（`calls=1`），均落在 `0.99 * 0.003240 = 0.003208` 附近且一次接受。

#### 5) 开发评估集与正式评估集、补位种子、训练场景种子是否互不相交
- **意见**：**部分同意**——实测当前使用到的种子集合互不相交，但 **`crn.py` 对训练场景种子的保护代码存在遗漏**（见新发现 N6）。
- **理由与证据（事实）**：
  - 实测 `/tmp/rmpi_recheck_M3/check_all.py`：
    - 开发评估集 `30,000,000–30,000,199`、正式评估集 `10,000,000–10,000,199`、补位种子 `20,000,000+` 三者两两交集为空；
    - 对全部计划训练种子 `{0, 1, 2, 100}` 遍历 200 轮 × 30 环境（共 24,000 个 `train_scene_seed`），与开发评估集、正式评估集、补位种子的实际碰撞数均为 0。
  - 源码缺口：`rmpi_square/crn.py:25-30` 中 `train_scene_seed` 仅写了 `if EVAL_SEED0 <= value < EVAL_SEED0 + 10_000:`，没有排除 `DEV_EVAL_SEED0` 和 `FILL_SEED0` 区间，且 `tests/test_m3_evalset.py` 未测试 `train_scene_seed`。

#### 6) 对耗时估算算式（C4）的复核
- **意见**：**同意**审查对 C4“部分通过（缺同卡减速 R1-2）”的判断。
- **理由与证据（事实）**：
  - 在 `/tmp/rmpi_recheck_M3/verify_deep.py` 中用 `runs/M3/timing/sfg/timing.json` 独立验算交付 §6.1：`21*97.15 + 37.51 + 0.64 + 589.82 + 34028.7 = 36696.8 s (10.19 h)`，与交付的 `36767 s (10.21 h)` 基本一致（约 70 s 差异来自轮数与插值细节）。
  - 另观察到一个细节（事实）：`timing.json` 中小回放（`replay_n=2429`）单步更新耗时 `35.46 ms`（critic `23.15 ms` + actor `12.23 ms`），反而慢于 68k 回放的 `32.02 ms`（critic `20.71 ms` + actor `11.24 ms`）与暖启动 critic 的 `20.40 ms`（推测为第 1 训练轮期间存在短暂系统波动或 GPU 频点差异）。按两者线性插值得到的估算略偏保守（约高估 3–5%），可接受。

---

### 1.3 对审查 §6 第一条观察的意见

> 问题：提案距离约为 `δ` 的 400 倍，`u′` 又来自提案，这是否符合派发的写法，是否值得在开发运行前做额外检查。

- **是否符合派发写法（事实）**：**符合**。`tasks/M3_dispatch.md` §3.2–3.5 明确规定：每回合内对提案参数 `θ̃` 交替做 `U·ℓ_e` 次更新（`U=1`，Square 平均回合长 ~320 步），评论家 TD 目标用 `u′ = f_{θ̃}(o′, ξ=0)`，回合末再按 `δ=0.01` 投影回 `θ` 且保留 `actor_opt` 状态。实现忠实执行了派发规格。
- **实测机制剖析（事实）**：在 `/tmp/rmpi_recheck_M3/verify_deep.py` 中，用真实 `obs_rollout.npz` 的 512 条观测先预热评论家 200 步，再分别用三个候选学习率 `{3e-7, 3e-6, 3e-5}` 跑满一个典型回合的 320 步交替更新并提交，实测如下：

| `sfg_actor_lr` | 步 1 `d` | 步 50 `d` | 步 320 `d`（相对 `δ`） | `α` | `cos(dir@10, dir@320)` | `max\|u′\|`（初始 `4.08`） | `abs_q`（初始 `0.30`） | `Q(θ0)→Q(committed)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `3e-7` | `0.0009` | `0.0372` | `0.2816`（28×） | `0.0355` | `0.8240` | `4.112` | `0.3996` | `0.3257 → 0.4043` |
| `3e-6` | `0.0087` | `0.3659` | `2.6694`（267×） | `0.0038` | `0.7710` | `4.381` | `0.6166` | `0.3257 → 0.5844` |
| `3e-5` | `0.0877` | `3.5706` | `15.6958`（1570×） | `0.0010` | `0.5561` | `5.750` | `0.8624`（峰值 `0.934`） | `0.3257 → 0.8342` |

  注：真实定时跑（`timing.json`）在 `lr=3e-6` 下 `d` 达 `4.04–4.56`（~400–455×`δ`），与上述 267×`δ` 同量级。
- **判断与建议（事实 + 推测）**：
  1. **不建议擅自修改 SFG 算法**（例如把 `u′` 改为用已提交 `θ` 或把 `U` 改小），因为那会偏离已批准的派发规格与原文设计；
  2. **但值得在开发运行前做两项防护/检查**：
     - **实测隐患**：在 `lr=3e-5` 下，仅 1 步更新 `d` 就已达 `8.8×δ`，320 步后 `d=15.7`（相当于 112 维单位方差向量范数 `~10.6` 的 1.5 倍），方向余弦从 `0.82` 跌至 `0.56`，且在 0/1 稀疏奖励、320 步回合、`γ=0.995` 的任务上 `abs_q` 仅 160 步就飙升到 `0.934`——这属于典型的 OOD `u′` 引发的 Q 值高估。推测在 100 万步运行中 `lr=3e-5` 极易发生 Q 发散、性能崩塌或 `NaN`。
     - **建议动作**：① 本轮先补上 **NaN/Inf 熔断**（见 N2），防止 `lr=3e-5` 跑出 `NaN` 后静默空烧 10 小时；② 在 R1-2 跑同卡测速时（只需数分钟），顺带或另用 1–2 个训练轮检查 `lr=3e-5` 在真实闭环采集下是否发散，并记录第二阶段开发运行中 `abs_q_mean`、`q_loss`、`commit_d_mean`、`commit_paths`（若出现大量 `fallback` 或 Q 爆炸可提前知情，但不改变选参规则）；③ 保留 `lr=3e-7` 候选（从上述数据看，它是三个候选中唯一把 `d` 控制在几十倍 `δ` 且方向高度一致的档位）。

---

## 2. 新发现

### N1【阻塞开发运行】`SFGMethod.__init__` 独占关闭 `cudnn.allow_tf32`，破坏方法间公平性、起点基线与暖启动 CRN 一致性
- **描述（事实）**：
  - 本环境 PyTorch 默认值为 `torch.backends.cuda.matmul.allow_tf32 = False`、**`torch.backends.cudnn.allow_tf32 = True`**。
  - 方法 1、2、4、5、6、7 全程保持默认 `cudnn.allow_tf32 = True`；唯有 SFG 在 `SFGMethod.__init__`（`rmpi_square/methods/sfg.py:32`）调用 `disable_low_precision()`（`rmpi_square/sfg.py:16`），将全局 `torch.backends.cudnn.allow_tf32` 设为 `False`。
  - 冻结视觉编码器（ViT）的图像输入层使用 cuDNN 卷积，导致 **SFG 独享一套不同的视觉特征编码**，进而导致同一初始参数 `θ0` 在相同评估场景与相同暖启动 CRN 下，SFG 与其余 6 个方法的行为与得分完全分叉。
- **证据（事实）**：
  1. 独立脚本 `/tmp/rmpi_recheck_M3/check_all.py` 在 `obs_rollout.npz` 上实测：
     - `encode max_abs_diff (cudnn TF32 on vs off): 1.249e-02`
     - `sample max_abs_diff (from diff encode):     2.633e-03`（接近 RMPI 整轮动作 RMS 上限 `0.00324`）
     - `sample max_abs_diff (same encode, cudnn off): 0.000e+00`（说明 `adapter.sample` 的线性层原本就是纯 fp32，差异 **100%** 来自 cuDNN 视觉编码）
  2. 已有冒烟产物 `runs/M3/smoke/*/eval.jsonl` 第 1 行（step 0，训练前，同一 `θ0`、同一 8 个场景）：
     - 其他 6 个方法（`frozen / fullchain_pg / rmpi / rmpi_iso / rmpi_shared / es_lowdim`）全部完全一致：`4/8 = 0.500`，`lengths=[239, 349, 400, 400, 278, 400, 400, 262]`，`success_flags=[1, 1, 0, 0, 1, 0, 0, 1]`；
     - `sfg` 独自不同：**`3/8 = 0.375`**，`lengths=[254, 400, 400, 400, 260, 184, 400, 400]`，`success_flags=[1, 0, 0, 0, 1, 1, 0, 0]`。
  3. 已有冒烟暖启动第 0 轮 `runs/M3/smoke/*/metrics.jsonl` 第 1 行（同一 `θ0`、同一场景与白噪声）：
     - 其他 5 个训练方法全为 `osc_overflow_rate=0.0, gripper_sign_flip_rate=0.000625`；
     - `sfg` 独自偏离为 `osc_overflow_rate=0.00125, gripper_sign_flip_rate=0.001875`。
  4. 已有 200 场景正式评估 step 0：
     - `runs/M2/timing/{fullchain_pg,rmpi,es_lowdim}/eval.jsonl` 第 1 行全为 **`94/200 = 0.470`**；
     - `runs/M3/timing/sfg/timing.json` 的 `eval0` 为 **`84/200 = 0.420`**——起点即比其他方法低 **5.0 个百分点（10/200 场景翻转）**。
  5. 独立脚本 `/tmp/rmpi_recheck_M3/verify_smoke_tf32.py` 在 GPU1 上对同一 `ad.theta0` 仅切换 `torch.backends.cudnn.allow_tf32`，逐位复现了上述差异：
     - `cudnn.allow_tf32=True : 4/8 rate=0.5 lengths=[239, 349, 400, 400, 278, 400, 400, 262] flags=[1, 1, 0, 0, 1, 0, 0, 1]`
     - `cudnn.allow_tf32=False: 3/8 rate=0.375 lengths=[254, 400, 400, 400, 260, 184, 400, 400] flags=[1, 0, 0, 0, 1, 1, 0, 0]`
- **严重程度**：**阻塞开发运行**（直接破坏方法间公平比较与 CRN 一致性；如果带此缺陷跑开发与 M4，SFG 的起点、全部 21 个评估点以及暖启动回放都与其他 6 个方法不在同一口径下）。
- **建议处理方式**：
  - **推荐方案 A**：从 `disable_low_precision()` 中移除 `torch.backends.cudnn.allow_tf32 = False`（保留 `matmul.allow_tf32 = False` 与 `set_float32_matmul_precision("highest")`）。理由：SFG 的评论家（`FusedEnsemble`）与演员（`mlp.6`）全部为线性/einsum 层，不含任何 Conv2d，不经过 cuDNN，因此 SFG 自身的训练计算仍严格保持纯 fp32、不开启 TF32；同时冻结视觉编码器与 M1/M2 及其他 6 个方法逐位一致，起点基线统一回 `94/200`（冒烟 `4/8`），暖启动 CRN 逐位对齐。改完后重跑 SFG 冒烟验证 `eval0` 与暖启动和其余方法逐位一致。
  - 备选方案 B（需用户批准）：在 `train.py` 入口（`load_adapter` 之前）对全部 7 个方法统一设 `cudnn.allow_tf32 = False`。注意这会把所有方法的正式起点基线从 `94/200` 变为 `84/200`，且须重新核对 M1/M2 回归测试。

### N2【应在本轮修改】SFG 缺少 NaN/Inf 数值防护；`project_proposal` 在提案含 NaN 时静默毒化 `self.theta`，且极端 fallback 违反 `d ≤ δ`
- **描述（事实）**：
  1. `rmpi_square/sfg.py:61-139` 与 `rmpi_square/methods/sfg.py:216-284` 无任何 `isfinite` 检查。当 `theta_tilde` 出现 `NaN` 时，`project_proposal` 的 `d_full <= delta` 与 `_within_tol` 均为 `False`，走完 8 次比例 + 24 次二分后进入 `fallback`，设 `alpha = 0.0`（或 `1e-12`），最后计算 `committed = theta + float(alpha) * direction`——因 IEEE 754 中 `0.0 * NaN == NaN`，`committed` 仍含 `NaN`，静默覆盖 `self.theta` 且程序不会报错，会继续空跑数小时。
  2. `rmpi_square/sfg.py:127-129`：当 `dist_at(1e-12) > delta` 时，`fallback` 仍把 `alpha` 设为 `1e-12` 并提交（满足 `d > delta`），违反派发 §3.2“提交满足 `d ≤ δ` 的最大 `α`”（此时应为 `alpha = 0.0`）。
- **证据（事实）**：
  - `/tmp/rmpi_recheck_M3/verify_deep.py` 实测输出：
    `NaN proposal -> path=fallback, alpha=0.0, d=nan, d_committed=nan, committed_has_nan=True`
- **严重程度**：**应在本轮修改**（100 万步长跑且第二阶段包含激进学习率 `3e-5`，无熔断极易浪费 10 小时 GPU 算力）。
- **建议处理方式**：
  - 在 `project_proposal` 开头检查 `torch.isfinite(theta_tilde).all()` 和 `math.isfinite(d_full)`，非有限时直接抛 `FloatingPointError`（或在 `_critic_update`/`_actor_update` 检测到非有限 loss/参数时立即抛错终止，记录失败日志）；
  - `project_proposal` 在 `alpha == 0.0` 时直接返回 `theta.detach().clone()` 而不做 `theta + 0.0 * direction`；`dist_at(1e-12) > delta` 时令 `alpha = 0.0`、`d_committed = 0.0`。

### N3【应在本轮修改】`scripts/m3_select.py` 会将 `NaN` AUC 静默选为赢家，且存在浮点边界下溢与 `selection.json` 覆盖问题
- **描述（事实）**：
  1. 若某个候选（尤其是排在首位的 `sigma=0.035` 或 `lr=3e-7`）的 `auc` 为 `NaN`，Python 中 `max` 比较 `(other, ...) > (nan, ...)` 为 `False`，随后的 `(nan - default) < MARGIN` 也为 `False`，`select_sigma` / `select_lr` 会**直接选出 `NaN` 对应的超参数**并写出 `m4_square.yaml`。
  2. 阈值比较 `(means[best] - means[0.07]) < MARGIN` 无浮点容差：当某候选恰好比默认高 `1.00` 个百分点（如 `0.57` vs `0.56`），二进制浮点差 `0.57 - 0.56 = 0.009999999999999898 < 0.01`，会被误判为“高不到 1 个百分点”。
  3. `scripts/m3_select.py:141` 每次运行直接覆盖 `root / "selection.json"`；按用户实际流程先跑 `--phase 1` 再跑 `--phase 2 --sigma ...` 时，第二阶段会覆盖掉第一阶段的选择记录。
- **证据（事实）**：
  - `/tmp/rmpi_recheck_M3/verify_smoke_tf32.py` 实测输出：`NaN auc in 0.035: best=0.035, chosen=0.035 (NaN silently accepted!)`；
  - Python 实测：`0.57-0.56 = 0.009999999999999898 < 0.01? True`。
- **严重程度**：**应在本轮修改**（可并入 R1-4 一并修改）。
- **建议处理方式**：在 R1-4 的输入校验中强制要求 `math.isfinite(auc)` 且 `0.0 <= auc <= 1.0`；余量比较改为 `< MARGIN - 1e-12`；分阶段写 `selection.json` 时先读入已有内容合并更新（或分别写 `selection_phase1.json` / `selection_phase2.json`）。

### N4【应在本轮修改】`train.py` 重跑同一输出目录时不清理旧 `theta_step_*.safetensors`，`runs/M3/smoke/sfg/` 已残留旧检查点
- **描述（事实）**：`rmpi_square/train.py:242-246` 启动时仅删除旧的 `metrics.jsonl` 和 `eval.jsonl`，不删除旧 `summary.json`（R1-4 已指出）也不删除旧 `theta_step_*.safetensors`。若某次运行中途重跑且步数对齐点略有变化，同一目录会混存多次运行的检查点文件。
- **证据（事实）**：实查 `ls -lh runs/M3/smoke/sfg/theta_step_*.safetensors`：
  - `theta_step_0.safetensors`（52M，15:26）
  - `theta_step_4564.safetensors`（52M，15:27，最终重跑）
  - `theta_step_4578.safetensors`（52M，13:57，旧运行残留）
  - `theta_step_4612.safetensors`（52M，13:12，更早运行残留）
- **严重程度**：**应在本轮修改**（并入 R1-4；另顺记单次 1M 步运行约写 21–22 个 52 MB 检查点 ≈ 1.14 GB，开发 18 次 + M4 19 次合计约 42 GB，本机磁盘剩 917 GB 充裕，但迁移时需留足空间）。
- **建议处理方式**：在 `train.py` 启动清理阶段同步删除输出目录下已有的 `summary.json` 与 `theta_step_*.safetensors`。

### N5【应在本轮修改】并发与换服务器可复现性：非 SFG 作业未限制 CPU 线程数；主机内存峰值较高且 `PinnedRowGather` 延长旧表存活期
- **描述（事实 + 推测）**：
  1. 本机 256 逻辑核，PyTorch 默认 `torch.get_num_threads() = 128`（实测）。目前仅 SFG 内部设了 4 线程；方法 2、4、5、6、7 以及 `scripts/m3_dev_commands.sh` 均未设置 `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS`。4 并发训练时（外加 4×30=120 个 MuJoCo 子进程）未限线程的非 SFG 作业容易争抢 CPU，在核数较少的迁移服务器上会明显放大并发减速。
  2. `runs/M3/timing/sfg/timing.json` 显示 68k 决策时主进程 RSS 已达 `14.77 GB`（且本机无 Swap）。实读 `rmpi_square/data.py:219-227, 323` 与 `rmpi_square/sfg.py:173-184`：每轮 `cache_features` 用 `np.concatenate` 重分配整张 `_next_feat`（68k 时约 2.8 GB），且 `_feat` 满 65,536 行时倍增到 131,072 行（5.44 GB）；在此期间 `PinnedRowGather._slots`（`critic_gather` 与 `actor_gather` 各持一份）继续持有旧数组引用直到下一轮首次取行才释放，导致瞬时主机 RAM 峰值可达 ~18–20 GB/进程（再加 30 个仿真子进程）。本机 251 GiB 内存安全，但若换到 64–128 GiB 内存的服务器跑 4 并发存在主机 OOM 风险。
- **证据（事实）**：`free -h`（251 GiB RAM，0 Swap）；`nproc`（256）；`check_all.py`（默认 `num_threads=128`）；`timing.json`（`rss_mb=14771.3`）。
- **严重程度**：**应在本轮修改**（线程限制并入 R1-3 排队脚本与 R1-2 测速；内存与磁盘需求写入文档以保证换服务器可复现）。
- **建议处理方式**：
  - 在 R1-3 排队命令中对所有方法统一导出 `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`（并在 R1-2 实测验证对 `rmpi` 无负影响）；
  - 可选在 `SFGMethod.end_round` 结束后清空 `critic_gather._slots` / `actor_gather._slots` 以避免在 `cache_new_episodes` 期间双份持表；
  - 在交付/排队脚本注释中写明 4 并发对主机内存（建议 ≥128 GiB）和磁盘（~42 GB）的要求。

### N6【建议】`crn.py` 的 `train_scene_seed` 未排除开发评估集与补位种子区间
- **描述（事实）**：`rmpi_square/crn.py:25-30` 仅排除 `[EVAL_SEED0, EVAL_SEED0 + 10_000)`，未排除 `DEV_EVAL_SEED0`（`30,000,000` 起）与 `FILL_SEED0`（`20,000,000` 起）。虽在 `{0, 1, 2, 100}` × 200 轮 × 30 环境下实测 0 碰撞，但在将来增加新种子（如 M5 扩到 5 个种子）时存在理论碰撞可能。
- **证据（事实）**：`rmpi_square/crn.py:25-30`；`tests/test_m3_evalset.py` 未导入或测试 `train_scene_seed`。
- **严重程度**：**建议**（当前 4 个种子无碰撞，但不妨顺手补齐，且修改不会改变种子 `{0, 1, 2, 100}` 的任何现有场景序列）。
- **建议处理方式**：在 `train_scene_seed` 中同时避开 `[DEV_EVAL_SEED0, DEV_EVAL_SEED0 + 10_000)` 与 `[FILL_SEED0, FILL_SEED0 + 10_000)`，并在 `tests/test_m3_evalset.py` 中补充测试。

### N7【建议】少量测试覆盖与代码卫生细节
- **描述（事实）**：
  1. `tests/test_m3_aim.py` 仅直接测了 `calibrated.calibrate`，未覆盖 `rmpi_square/methods/common.py:51` 的 `finish_block`（方法 4/5/7 入口）与 `es_lowdim.py:129-134`；
  2. `rmpi_square/train.py:210-219` 为 `sfg` 与 `frozen` 同样构造了未使用的 `CriticBundle`（徒占部分显存）；
  3. `scripts/m3_dev_commands.sh:9-23` 声称“仅打印”，却在执行时建目录并重写 `configs/m3_dev/*.yaml`。
- **严重程度**：**建议**。
- **建议处理方式**：`test_m3_aim.py` 补充 `finish_block` 与 `es_lowdim` 用例；新排队脚本做到纯打印无写盘副作用；`CriticBundle` 按 `method` 需要延迟或条件创建（可选，避免改动过多）。

---

## 3. 总结

- **对首轮审查核心结论的意见**：**部分同意，不完全同意**。
  - **同意**：SFG 的算法数学公式、更新次数、投影机制及三项提速改动本身实现正确；单精度 critic 差异确实源于舍入与 Adam 对近零梯度的敏感；`calibrated.py` diff 与瞄准系数路径符合规定；**R1-1、R1-2、R1-3 须在开发运行前改掉，R1-4、R1-5 应在本轮一起改**。
  - **反对 / 重要更正**：反对审查 §0 “没有发现会改变训练结果的错误”。**新发现 N1（`SFGMethod` 独占关闭 `cudnn.allow_tf32`）已实测改变 SFG 的视觉编码、起点评估（正式 200 场景 `84/200` vs 其他方法 `94/200`，冒烟 `3/8` vs `4/8`）及暖启动轨迹，直接破坏方法间公平比较与 CRN 一致性**，必须升级为**开发运行前的阻塞项**。
- **§7 的修改清单是否足够**：**不够**。建议在 §7 原有 5 项基础上扩充为以下本轮修改清单（经用户审批后派发 Cursor 修改）：
  1. **【新增・阻塞】N1**：统一 `cudnn.allow_tf32` 口径（推荐从 `disable_low_precision()` 移除 `cudnn.allow_tf32 = False`，保留 `matmul.allow_tf32 = False`，使 SFG 与其他 6 方法共用同一冻结视觉编码器与 `94/200` 基线；重跑 SFG 冒烟验证 `eval0` 与暖启动逐位一致）。
  2. **R1-1（细化）**：SFG 在**本轮采集的决策观测**上按逐元素 RMS 记录 `action_rms`（可选附记 `probe_action_rms`），`kl / first_derivative / snr_proxy` 记为 `None`。
  3. **R1-2**：在 GPU1 上实测 SFG + `rmpi`、SFG + SFG 同卡减速与整卡显存峰值（并在统一 CPU 线程数设置下测），更新并发方案。
  4. **R1-3 + N5**：编写无写盘副作用的排队脚本（无小数点会话名、失败续跑、已完成跳过、汇总日志），并对全部作业统一导出 `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`。
  5. **R1-4 + N3 + N4**：`m3_select.py` 补全全部 `config.json` / `summary.json` 校验、`math.isfinite(auc)` 检查、`MARGIN - 1e-12` 容差、`selection.json` 合并写回、演示模式禁止写 `configs/`；`train.py` 启动时同步清理旧 `summary.json` 与旧 `theta_step_*.safetensors`。
  6. **【新增・应修】N2**：SFG 增加 `NaN/Inf` 检查与熔断；修复 `project_proposal` 在 `alpha=0.0` 时 `0.0 * NaN` 及 `d(1e-12) > δ` 时违反 `d ≤ δ` 的边界问题。
  7. **R1-5**：拆分 `torch.set_num_threads(4)` 至 `SFGMethod.__init__` 或独立函数。
  8. **【建议・可选】N6 / N7**：`crn.py` 同时保护开发评估集与补位种子区间；`test_m3_aim.py` 补 `finish_block` / `es_lowdim` 单测。
