# M3 复核 r3

> 复核人：Antigravity（Configured model: Gemini Carbon (High) / `gemini-4-carbon-high`）。日期：2026-12-21。
> 复核范围：独立重审 `Docs/PLAN.md`、`Docs/response_matched_policy_improvement/` 全部理论文档与参考代码、`rmpi_square/` 与 `configs/` 全部训练实现、在跑 `runs/M3/dev/phase1/` 与 `runs/M2/` 产物、提交 `2632492`（相对 `81e37bd`）的 r5/r6 脚本修改，以及 M4 正式实验准备度。
> 运行限制核对：全程设置 `CUDA_VISIBLE_DEVICES=""`、未占用任何 GPU、未启动任何仿真环境或训练评估；CPU 线程全程限制在 `<= 4`、内存 `< 2 GB`；所有一次性验证脚本与输出均在 `/tmp/rmpi_recheck_M3_r3/`；仓库内除新建本文件 `tasks/M3_recheck_r3.md` 外零修改。

---

## 1. 总结

1. **训练实现无代码错误**：从理论公式逐项推导并用 CPU 数值实验核对，`rmpi_square/` 中 7 个方法的采样器、JVP/VJP、探索协方差、半马尔可夫回报与 TD bootstrap、中途终止块完整得分、步长校准与上限、参数写回和公共随机数均实现正确，在跑 8 个作业跨 GPU0/GPU1 的第 0 步评估与同 $\sigma$ 首轮暖启动逐位一致。
2. **正在跑的第一阶段不需要停下**：继续跑完既能按预定规则完成 $\sigma$ 选择，又能补齐不用评论家选方向的 `fullchain_pg` 等关键对照数据，所有已产出与在跑数据均完全有效。
3. **进入第二阶段和 M4 前必须先做的事**：第一阶段跑完后可按序跑 `m3_select.py --phase 1`、修正或留意 `m3_concurrency.py` 100 万步推算公式两处口径偏差后做 F4 与第二阶段 SFG，但**若第一阶段 15 个运行与第二阶段 SFG 均无显著高于冻结起点（开发集 `72/200 = 36.0%`）的提升，进入 M4 前必须先暂停做低成本单种子机制诊断**（优先排查 `CriticBundle` 严重过拟合记忆回放状态、25 步块稀疏终端奖励下 $n=30$ 梯度信噪比不足及仅训 `mlp.6` 的限制），并补齐 M4 共享队列脚本、按种子分组的起点核对、发散种子配对规则和量化的 3 种子去留标准。

---

## 2. 发现的问题

### Q1【第二阶段或 M4 前修改（训练配方与实验诊断项，非代码实现 bug）】`CriticBundle`（`Q1/Q2/V`）严重过拟合记忆回放场景（`q_loss ≈ 1e-4`、`v_loss ≈ 2e-5`），导致评论家动作梯度退化为近零信号且价值基线在未见场景上方差反超常数基线

- **描述（事实 + 推测）**：
  - **事实（源码与在跑日志）**：`rmpi_square/critics.py:45-50` 将 `10,377` 维冻结条件特征（`81 × 128 = 10,368` 维 ViT patch 特征 + `9` 维本体状态，占输入维度的 `98.93%`）与 `112` 维归一化请求动作直接拼接送入 `3 × 512` LayerNorm+ReLU MLP（单网约 `5.90M` 参数，无 weight decay、无特征降维瓶颈、无 `(u - base)/σ` 动作残差输入），暖启动后首轮训练 `2,000` 步（`batch=256`，约 `512,000` 样本次 ≈ 对 `~1,600` 条决策重复 `320` 轮），此后每新增 `~250` 条决策再训练 `500` 步（`128,000` 样本次）。这与参考小实验 `Docs/response_matched_policy_improvement/checks/visual_probe.py:150-158` 及 `online_probe.py:66`（特征仅 `12` 维、网络宽 `48`、显式输入 `a - ref`、暖启动仅训 `32` 步/每轮 `6` 步、`batch=32`）存在巨大反差。
  - **事实（在跑数据印证）**：Square 二值成败回报的不可约贝叶斯方差约为 `0.15–0.23`，但在跑第一阶段 6 个作业的 `v_loss` 首轮即跌至 **`0.00000–0.00005`**、全程仅 **`0.00001–0.00145`**，`q_loss` 全程仅 **`0.00004–0.00124`**，说明 `Q` 和 `V` 几乎 100% 靠高维视觉特征逐条背下了历史场景成败；与此同时，评论家第一方向 $p_1$ 在新鲜交互上的真实回报导数 `first_derivative` 正负比例近似抛硬币（如 `sigma_0.035/rmpi` 80 轮中 `P(>0) = 0.463, t = -1.13`；`rmpi_iso` 83 轮 `t = -0.09`），`snr_proxy = E/V` 均值 `0.85–1.24`（中位数 `0.59–0.97`）与纯零信号理论分布一致。
  - **事实（CPU 控制变量实验印证）**：在 `/tmp/rmpi_recheck_M3_r3/verify_critic_and_snr.py` 与 `fast_check_latest_and_fix.py` 中构造含强真实动作奖励斜率（`slope_a = 8.0`，沿真方向 $b_{\mathrm{true}}$ 移动 `+0.1` 可提升约 `+19` 个百分点成功率）的 `N=1,600, σ=0.035, D=112` 数据集：
    - 现行 `CriticBundle`（`3×512`，`2000` 步，原始 `[feat, u]`）：`feat_dim=10377` 时 `V` 训练 MSE `0.00025`、**未见测试集 MSE `0.2196`（高于简单常数均值基线的 `0.2125`）**，`Q` 训练损失 `0.000095`，**`∇_a Q` 与真实改进方向 $b_{\mathrm{true}}$ 的批量平均余弦仅 `+0.0052`**（`feat_dim=32` 时同样过拟合至 `V` 训练 MSE `0.00053`、测试 MSE `0.2177 > 0.2095`、平均余弦 `-0.0291`，信号完全湮没）；
    - 同数据集换用参考实现风格的轻度正则化残差评论家（宽 `64`、输入拼接 `(u - base)/σ`、`AdamW wd=1e-2`、`80` 步）：`V` 未见测试集 MSE 降至 **`0.1882`**（逼近贝叶斯最优 `0.1753`），**`∇_a Q` 与 $b_{\mathrm{true}}$ 的批量平均余弦恢复至 `+0.4362`（逐样本余弦均值 `+0.4165`）**。
  - **推测**：代码忠实实现了 `tasks/M2_dispatch.md` §3.6 的规格（非代码 bug），但该评论家/基线过拟合极可能是方法 4–7 选出的二维子空间 $P$ 缺乏任务梯度信号、且价值基线 $V$ 未能降低策略梯度方差的主要原因之一。
- **证据**：
  - 源码：`rmpi_square/critics.py:13-55, 85-169`；对照 `Docs/response_matched_policy_improvement/checks/visual_probe.py:150-158`、`online_probe.py:66-74`。
  - 命令与输出：`/tmp/rmpi_recheck_M3_r3/analyze_live_runs.out`、`/tmp/rmpi_recheck_M3_r3/verify_critic_and_snr.out`（见 `task-91` 日志）、`/tmp/rmpi_recheck_M3_r3/fast_check_latest_and_fix.out`。
- **严重程度**：**第二阶段或 M4 前修改**（不停止第一阶段；若第一阶段与第二阶段跑完后曲线仍无明显上升，必须在启动 M4 前先做该项低成本诊断，见 §4 C.3）。
- **建议的处理方式**：第一阶段和 SFG 阶段保持现有代码跑完以保证对照口径统一；若进入 M4 前确认为无提升，先在单种子上用留出回放验证集监控 `Q/V` 样本外损失，并测试“视觉特征线性瓶颈降维 + 拼接 `(u - base)/σ` + weight decay / 大幅减少每轮 `critic_steps`”。

---

### Q2【第二阶段或 M4 前修改】`scripts/m3_concurrency.py` 的 100 万步同卡时长推算函数 `estimate_1m_seconds` 存在两处公式/回退缺陷，另有两处命令行与 `--quick` 细节

- **描述（事实）**：
  1. **`sfg_rmpi_rmpi` 推算把全轮稀释后的慢化比套在 GPU 子项上，系统性低估 `rmpi` 同卡时长**：`scripts/m3_concurrency.py:1574-1583` 调用 `estimate_1m_seconds` 时，将 `collect_slowdown` 设为实测采集慢化比 $s_{\mathrm{collect}}$，却将 `critic_slowdown` 与 `actor_slowdown` 设为**整轮墙钟慢化比** $s_{\mathrm{round}}$（而非 `train_s + direction_s + update_s` 自身的慢化比 $s_{\mathrm{gpu}}$），随后在第 1342 行计算 $T_{\mathrm{collect}} s_{\mathrm{collect}} + T_{\mathrm{gpu}} s_{\mathrm{round}}$。由于采集占 `rmpi` 单轮约 `75%–80%` 且以 CPU 仿真为主，与 SFG 同卡竞争 GPU 时必有 $s_{\mathrm{gpu}} > s_{\mathrm{round}} > s_{\mathrm{collect}}$，该式把 GPU 慢化重复稀释了一次（恒小于真实并发单轮耗时 $(T_{\mathrm{collect}} + T_{\mathrm{gpu}}) s_{\mathrm{round}}$）；此外 SFG 分支第 1342 行的 `other_round`（`proj_s`，每轮 30 次 GPU 采样前向）固定乘 `1.0` 未乘慢化比。
  2. **重叠不足或无重叠轮次时静默回退 `1.0×`（零减速）而非回退相邻指标或置 `None`**：`scripts/m3_concurrency.py:1335-1338` 写了 `s_X = 1.0 if X_slowdown is None else float(X_slowdown)`。
     - 当 `sfg_warmup_critic` 与对方忙碌区间的重叠占比略低于 `90%`（例如 `87.5%`）时，第 1538 行将 `sfg_warmup_critic_per_step_s` 置 `None`，第 1338 行随之静默令 **`s_warm = 1.0`**（假定 2.5 万步暖启动评论家完全无并发减速），而非回退采用同核的 `train_critic_per_step` 慢化比 `s_critic`；
     - 更极端地，若伴跑提前退出导致 `used_rounds` 为空（四个慢化比全为 `None`），`estimate_1m_seconds` 会把四个系数全部置 `1.0` 并输出**单跑 100 万步耗时**充当同卡并发推算值，不报错也不置 `None`。
  3. **次要细节**：
     - `print_tmux()`（第 1738–1746 行）未接收 `args.companion_lr` 与 `args.companion_seed`，运行 `m3_concurrency.py --companion-lr 3e-6 --companion-seed 101 --print-tmux` 仍打印不带伴跑参数的默认命令（默认伴跑 `3e-5`、种子 `100`；`tasks/M3_review_r8.md` §4 手写的命令已显式加上这两个参数，不受影响）；
     - `stage_specs()`（第 1766 vs 1786 行）在 `solo_sfg` 中写死 `"seed": 100`，而在 `sfg_rmpi` 的 `sfg_3e-6` 中省略 `"seed"`（回退到 `run_stage` 的 `seed` 参数），导致 `--quick` 模式下 `solo_sfg` 用种子 `100` 而 `sfg_rmpi` 用种子 `0`（正式 F4 模式下 `seed=100`，四段主测一致）。
- **证据（事实）**：
  - 源码：`scripts/m3_concurrency.py:1329-1345, 1538-1584, 1738-1800`。
  - 构造数据实测（`/tmp/rmpi_recheck_M3_r3/verify_b_and_c.py` 输出 `/tmp/rmpi_recheck_M3_r3/verify_b_and_c.out`）：
    - 当 `solo_rmpi` 稳态轮为 `24.0 s (collect) + 6.0 s (GPU) = 30.0 s`、同卡并发为 `26.4 s (1.10×) + 12.6 s (2.10×) = 39.0 s`（`s_round = 1.30×`）时，`estimate_1m_seconds` 算得单轮 `34.20 s`（比真实并发 `39.00 s` 少 `4.80 s/轮`，100 万步低估 `552.0 s = 9.2 min`）；
    - 当 `sfg_sfg` 暖启动评论家重叠率为 `87.5% < 90%`、`s_critic = 1.625` 时，报告输出 `s_warmup_critic = 1.0`；
    - 当全部慢化比为 `None`（0 个重叠训练轮）时，`estimate_1m_seconds` 静默输出单跑耗时 `seconds = 38834.6 s`。
- **严重程度**：**第二阶段或 M4 前修改**（跑正式 F4 前建议顺手修好，或由 Claude 在解读 F4 `report.json` 时按分项原始耗时重算 100 万步时长）。
- **建议的处理方式**：
  1. 在 `estimate_1m_seconds` 中：若 `round_slowdown is None`（无有效重叠训练轮），直接令 `seconds = None` 并写明 `note="no overlapping train rounds"`；`warmup_critic_slowdown is None` 时回退到 `critic_slowdown`；`sfg` 的 `other_round`（`proj_s`）乘 `actor_slowdown`（或 `round_slowdown`）；`rmpi` 直接从 `used_rows` 计算 `(train_s + direction_s + update_s)` 的实测慢化比传给 `critic_slowdown / actor_slowdown`（或直接用整轮 `wall_s * round_slowdown`）；
  2. `print_tmux` 透传 `--companion-lr` 和 `--companion-seed`；`sfg_rmpi` 的 `sfg_3e-6` 显式写 `"seed": MAIN_SFG_SEED`。

---

### Q3【第二阶段或 M4 前修改】M4 启动前缺少按种子分组的起点核对、M4 共享队列与汇总脚本、SFG 正式种子发散处理细则，以及可执行的 3 种子统计去留标准

- **描述（事实）**：
  1. **`scripts/m3_check_start.py` 直接用于 M4 多训练种子会误报错**：`m3_check_start.py:76-94` 的 `compare_start_records` 要求所有传入目录不仅第 0 步 `eval.jsonl` 相同，而且**首轮 `warmup` 的 5 个统计量也全部相同**。在 M4 中，训练种子 `0、1、2` 共享同一套正式评估场景（第 0 步 `94/200` 应跨全部 19/21 个目录逐位一致），但不同训练种子在首轮暖启动使用各自独立的 `train_scene_seed` 与 `eps_bank`，暖启动轨迹必然不同。把 3 个种子的目录一起传给 `m3_check_start.py` 会报错失败，按种子拆开跑又漏掉了跨种子的第 0 步评估一致性校验。
  2. **缺少 M4 共享作业队列脚本与汇总诊断脚本**：`scripts/m3_run_queue.py:137-180` 仅支持 `--phase {1, 2}` 且写死 `--seed 100` 和 `runs/M3/dev/`；仓库尚无面向 M4（种子 `0, 1, 2` × 6 个训练方法 + `frozen` 共 19 或 21 个运行，读取 `configs/m4_square.yaml`，强制每卡 SFG 槽位上限与 `startup.lock`）的队列脚本，也无生成 `Docs/PLAN.md` M4 所要求指标（AUC、最终成功率、配对差值、动作步幅、接受次数、方向诊断）的汇总脚本。
  3. **缺少正式种子中 SFG 发散时的配对统计规则**：`Docs/PLAN.md` 规定了 M3 第二阶段 SFG 某学习率 `non_finite` 时淘汰该候选，但未规定选定学习率后，若 M4 三个正式种子中有 1 个种子中途 `non_finite` 停止时如何做配对比较（停止重审、按失败前曲线外推 `0` 还是按 `BENCHMARKS.md` §3.5 单列缺跑不计入配对均值）。
  4. **M4 去留判断标准与 3 种子区间估计尚未量化锁定**：
     - `BENCHMARKS.md` §3.4 写“配对重采样区间”，但在 **$S=3$ 个种子**下，配对百分位自助法（bootstrap）仅有 $3^3 = 27$ 个重采样且全落在 $[\min d_s, \max d_s]$ 内——**在真实差值为 0 的零假设 $H_0$ 下，3 个种子同号的概率高达 $2 \times (1/2)^3 = 25.0\%$，此时 100% 的 bootstrap 重采样都会排除 0（假阳性率 25%）**；而双侧符号/置换检验最小可达 $p = 0.25$，永远无法在 $\alpha=0.05$ 下显著；若改用双侧 95% 配对 $t$ 区间（$\mathrm{df}=2, t_{0.975,2}=4.3027$），80% 检验力在 Square 上仅能分辨 **`4.2–8.2` 个百分点的 AUC 差距**（及 **`11.4–16.3` 个百分点的最终成功率差距**，详算见 §4 C.1）。
     - `PLAN.md` 与 `BENCHMARKS.md` 尚未写明 M4 通过去留判断的具体量化门槛（例如：主方法须在 3 个种子上相对 `frozen` 平均 AUC 提升多少，以及若主方法优于 `frozen` 但与 `es_lowdim` / `rmpi_iso` 持平时是终止还是收缩主张进入 M5），也未明确 M4 报告中的“方向诊断”仅指 `metrics.jsonl` 已记录的 `direction_diag` + `first_derivative` 符号统计，还是包含 `BENCHMARKS.md` §2 的四组独立样本交叉探针（后者目前未在 `rmpi_square/` 中实现）。
- **证据（事实）**：
  - 源码与文档：`scripts/m3_check_start.py:76-94`、`scripts/m3_run_queue.py:137-180`、`Docs/PLAN.md:36-37`、`Docs/response_matched_policy_improvement/BENCHMARKS.md:40-44, 81-88`。
  - 统计模拟：`/tmp/rmpi_recheck_M3_r3/verify_b_and_c.out`（§C.1）。
- **严重程度**：**第二阶段或 M4 前修改**。
- **建议的处理方式**：在 M3 选参结束、启动 M4 前：① 给 `m3_check_start.py` 增加按 `(seed, sigma)` 自动分组核对 `warmup`、跨全集核对 `eval_step0` 的模式；② 复用 `m3_run_queue.py` 的锁机制提供 `m4_run_queue.py`；③ 在 `PLAN.md` 中预先写死 M4 的三档去留判决线（通过进入 M5 / 收缩主张 / 暂停排查）、3 种子统计口径（建议逐种子原始值 + 配对均值差 + 双侧 95% 配对 $t$ 区间并注明 $\mathrm{df}=2$ 分辨力下限，禁用 3 种子百分位 bootstrap 作显著性判决）及正式运行发散处置规则。

---

### Q4【建议（方法间固有机制差异，非实现错误）】`fullchain_pg` 样本内方向选择导致 `snr_proxy` 虚高约 `25×`、方差收缩失效；其余四个方法受不同上限支配导致实际动作步幅相差 `2.3×`

- **描述（事实）**：
  1. **`fullchain_pg` 的样本内双蘸（double-dipping）效应**：`rmpi_square/methods/fullchain_pg.py:48-82` 忠实复现了 `online_probe.py:105-115` 的 `score` 基线：先在本轮 30 条新轨迹 `tape` 上求 `p = 114,800` 维全链得分梯度 `grad`，再将 `direction = grad / ||grad||` 送入 `calibrate(..., [direction], tape)` 在**同一批 `tape`** 上计算一维梯度 $g$ 与轨迹间方差 $V$。在高维低信噪比下，每个回合的高维梯度噪声向量都与全批平均方向呈强正相关，导致样本内方差 $V$ 坍缩、`snr_proxy = E/V` 严重虚高，方差收缩因子 $\sqrt{E/(E+V)} \to 1$ 且非线性得分检验 `actual >= 0.5 * pred` 自动恒过。
  2. **同配置下各方法每轮实际动作步幅（`action_rms`）天然不等**：在已完成的 $\sigma=0.035$ 运行中（上限 `cap = 0.001620`），`es_lowdim` 与 `rmpi` 主要受 `action_rms_cap` 截断（均值达上限的 **`97.3%`** 与 **`91.3%`**），而 `rmpi_iso`（`trace_ratio = 1.00`）与 `rmpi_shared`（`trace_ratio = 1.72 > 1`，说明 Square 的可达响应并非时间恒定偏移，共享时间噪声在可达子空间上的得分方差反而比各向同性高 `72%`）在上限生效前已被 $\sqrt{E/(E+V)}$ 和 Fisher 范数 $\sqrt{z^\top F z}$ 收缩，整程 `0%` 轮次触及上限，平均步幅仅为上限的 **`56.3%`** 与 **`43.0%`**（比 `es_lowdim` / `rmpi` 小一倍以上；与 `EVIDENCE.md` §3 旋转对照步幅变小的现象同源）。
- **证据（事实）**：
  - CPU 纯零信号模拟（`/tmp/rmpi_recheck_M3_r3/verify_math_and_adapter.out` §4，`50` 轮，`n=30, p=2000`）：预冻结二维基 `snr_proxy` 均值 `1.182`（中位数 `0.797`）、`action_rms/cap = 0.621`；而同批选方向的 `fullchain_pg` 在纯随机硬币奖励下 `snr_proxy` 均值飙升至 **`935.835`**、`action_rms/cap = 0.990`（`50/50` 接受）。
  - 真实 Square 运行印证（`/tmp/rmpi_recheck_M3_r3/analyze_live_runs.out`）：`runs/M2/timing/fullchain_pg` 的 `snr_proxy` 均值达 **`20.93`**（同种子同预算 `rmpi` 仅 **`0.85`**），`shrink = 0.975, kl = 0.1128`；`runs/M3/dev/phase1/sigma_0.035/*` 步幅占比见 §4 A.2 表。
- **严重程度**：**建议**（代码与参考实现完全一致，不得在 M3 中修改算法定义；但在汇报 M3/M4 的 `snr_proxy`、`accepted` 次数与步幅对照时，必须指出 `fullchain_pg` 的 `snr_proxy` 与 `rmpi*` 不可跨方法直接比较，且 `actual >= 0.5 * pred` 在局部线性区不具备过滤统计噪声的作用）。
- **建议的处理方式**：在 M3/M4 分析报告中注明该机制差异；若后续进入 M5，按 `BENCHMARKS.md` §4 与 `EVIDENCE.md` §4 补充等实际动作步幅的单步交叉诊断。

---

### Q5【建议】`m3_select.py` 分阶段调用参数提示，以及 M2/M3 暂缓的两项非功能性小修

- **描述（事实）**：
  1. `scripts/m3_select.py:390, 421-422`：`--phase` 默认值为 `"both"`（第一阶段刚结束、第二阶段未跑时若不加 `--phase 1` 会报 `phase 2 selection failed` 并以退出码 `1` 退出，不会误写 `configs/m4_square.yaml`）；第二阶段跑完后若单独运行 `--phase 2` 而不显式传 `--sigma <选定σ>`，脚本不会自动读取已生成的 `selection_phase1.json`，会报 `phase 2 needs --sigma or a completed phase 1`（直接运行默认 `--phase both` 或传 `--phase 2 --sigma <σ>` 则正常）。
  2. `tasks/M3_review_r6.md` 已记录暂缓、等第一阶段跑完再改的两项训练代码小点仍待 M4 前处理：`rmpi_square/train.py:240, 465` 写 `config.json` 与 `summary.json` 改为临时文件 + `os.replace` 原子落盘；`rmpi_square/data.py:398-406` 的 `ReplayBuffer.memory_bytes()` 补计 `Decision.feat`（约 `2.6 GiB`）。
- **证据（事实）**：`/tmp/rmpi_recheck_M3_r3/verify_b_and_c.out` Scenario C；`scripts/m3_select.py:390-433`、`rmpi_square/train.py:240, 465`、`rmpi_square/data.py:398-406`。
- **严重程度**：**建议**。
- **建议的处理方式**：`tasks/M3_review_r8.md` §4 第 1 条已正确写出 `scripts/m3_select.py --phase 1`，第 3 条建议同样明确写出 `scripts/m3_select.py --phase both`（或 `--phase 2 --sigma <σ>`）；两项代码小修在第一、二阶段全部结束后随 M4 准备一并合入。

---

## 3. 曲线没有上升的原因分析

### 3.0 首先排除实现错误（类别一：实现错误 — 未发现）

经独立推导与 CPU 数值实验核查，**没有找到任何训练实现错误**：
- 10 步流匹配 Euler 积分（`t: 1 → 0`、`zero_sampling=True`、`actor_scale=1.0`、`mlp_output_scale=1.0`、`n_action_steps=16`）、`ActionView` 切片与时间在前通道在后的 `[16, 7] → 112` 展平顺序，在 `adapter.sample`、`sampler.full`、`sampler._last(_prefix)` 间最大绝对误差为 **`0.000e+00`**；
- 局部 VJP、全链 VJP 与全链前向 JVP 满足精确伴随恒等式 $\langle v, J u\rangle = \langle J^\top v, u\rangle$（相对误差 `< 3e-7`），全链 JVP 与中心有限差分（`fd=1e-3`）一致（相对误差 `2.2e-3`），SFG `truncated_sample` 反向梯度与局部 VJP 误差为 **`0.000e+00`**；
- 协方差注水分解满足 $\operatorname{tr}(C)=112$、$\lambda_{\min}(C) \ge 0.25$、自由与触底特征值的 KKT 最优性条件相对误差 `1.78e-7`；共享时间噪声非对角同通道时间协方差 `0.75`、跨通道 `0.00` 与理论一致；
- 半马尔可夫回报 $G_t$（400 步超时不 bootstrap）、折扣权重 $w_t = \gamma^{T_t}$、TD 目标（成功终止、超时用真实第 400 步末态观测 bootstrap）与手算精确吻合（误差 `< 1e-12`）；块中途提前成功时保留完整 16 步请求计算高斯得分的无偏性经 20 万次蒙特卡洛闭式检验通过（偏差 `< 0.3 SE`）；
- 在跑全部作业中 `replay_max_abs` 恒为 **`0.000e+00`**，参数写回链路（采集、评估、`u'`、检查点保存）一致读取更新后的 `method.theta`，且已有 8 个第一阶段运行目录横跨 GPU0 与 GPU1 的第 0 步评估（`72/200`）逐场景逐位相同。

---

### 3.1 可能原因排序（按可能性从高到低）

#### 第 1 位【最可能｜类别二（评论家/批量超参数不合适）+ 类别三（多步块终端稀疏奖励信用分配方差）】：评论家与基线过拟合导致方向 $P$ 失去奖励梯度信号，叠加 ~20 个动作块共享单一终端成败位与每轮仅 $n=30$ 条轨迹，使每轮更新退化为纯噪声驱动的布朗随机游走

- **机制说明**：RMPI 依赖两步获取信号：① 旧评论家 $\nabla_a Q$ 提出的二维参数子空间 $P$ 必须覆盖正的真实任务导数能量（`IMPROVEMENT.md` §2 中 $u = \|\Pi b\|^2 > 0$）；② 新采集的 $n=30$ 条轨迹必须在该二维子空间上以足够信噪比估出导数正负。当前两步同时失灵：
  1. 如 **Q1** 所证，`CriticBundle`（`5.9M` 参数，`2000/500` 步更新，无残差输入与正则化）把 `q_loss` 和 `v_loss` 压到 `1e-5–1e-3`，靠 `10,377` 维图像特征背下训练场景成败，淹没了幅度仅 $\sigma \in [0.035, 0.14]$ 的动作微扰信号，导致 $P$ 的方向几乎不含真实任务上升分量，同时过拟合的 $V(o_t, t)$ 在新场景上无法有效降方差；
  2. 与 `EVIDENCE.md` 的单次决策小实验（每回合 $L=1$ 次决策）不同，Square 每回合平均约 `280–350` 环境步（$L \approx 18\text{--}25$ 个 16 步动作块，共 `~2,000–2,800` 个独立外加高斯随机数），却只有回合末一个二值成败信号。在 $L \approx 20$ 个块得分独立累加下，轨迹级 REINFORCE 得分方差放大约 $20$ 倍，$n=30$ 条轨迹仅相当于单步小实验中约 $30/20 = 1.5$ 个样本的等效信噪比；
  3. `calibrate` 的第三条回溯判据 `actual >= 0.5 * pred` 在步长很小的局部线性区近似退化为恒等式 `pred >= 0.5 * pred`，无法拒绝统计噪声更新（实测 `521/522` 轮一次接受、0 拒绝），于是每轮都沿着随机噪声方向走一步。
- **支持的证据（事实）**：
  - 全部 6 个长程运行的 `snr_proxy = E/V` 均值 `0.85–1.24`、中位数 `0.59–0.97`，与零信号中心 $F_{2,29}$ 分布（理论均值 `1.074`、中位数 `0.71`）吻合；
  - `first_derivative` 在 `sigma_0.035/rmpi`（80 轮）上 `P(>0) = 0.463, t = -1.13`，`rmpi_iso`（83 轮）`t = -0.09`，`rmpi_shared`（76 轮）`t = +0.95`，`0.140/es_lowdim`（92 轮）`t = +0.86`，均无统计显著正偏；
  - 21 个检查点的权重轨迹相干比 $\|\theta_{\mathrm{end}}-\theta_0\|_2 / \sqrt{\sum \|d_k\|_2^2}$ 在 6 个运行中分别为 **`0.874, 1.305, 1.052, 1.052, 1.157, 1.251`**（无相关随机游走理论值为 `1.00`，固定方向累积理论值为 `4.00–4.47`），相邻 5 万步位移余弦均值 `[-0.150, +0.096]`；
  - CPU 控制实验证实同数据量下轻度正则化 + `(u-base)/σ` 可将评论家动作梯度恢复余弦从 `+0.005` 提升至 `+0.436`。
- **反对的证据（事实）**：
  - `sigma_0.070/es_lowdim`（已完成，AUC `0.3767`，末次评估 `83/200`）95 轮 `first_derivative > 0` 比例为 `60.0%`（`t = +2.03`），提示回合级固定参数扰动（每个回合只采 2 个随机数 $z_e \in \mathbb{R}^2$，避免了 20 个动作块独立白噪声累加的 $L$ 倍得分方差！）可能有微弱信号；
  - 完全不用评论家选方向的 `fullchain_pg` 在第一阶段尚未跑完，暂不能单凭现有 6 条曲线断言是“评论家选错 $P$”占主导还是“$n=30$ 轨迹得分方差”占主导。
- **能区分它们的最便宜检验**：
  1. **零额外成本**：先看明早跑完的第一阶段 `fullchain_pg`（不用 $Q$）与随后第二阶段 `sfg`（不用轨迹得分估计、直接用每步 $Q$ 梯度）：
     - 若 `es_lowdim > rmpi` 或 `sfg` 上升，说明 20 块独立动作白噪声的轨迹得分方差是主瓶颈；
     - 若 `fullchain_pg`、`es_lowdim`、`rmpi`、`sfg` 全部平走，则问题不在“得分 vs 直接 Q”而在评论家过拟合或 `mlp.6` 参数限制。
  2. **极低成本离线检验（纯 CPU/单卡几分钟，零环境交互）**：从已跑完作业（或 1 轮短采）的回放中留出 20% 回合不参与训练 `Q/V`，直接测现行 `CriticBundle` 与“特征瓶颈 64 维 + `(u-base)/σ` + `wd=1e-2` + `50` 步”在留出回合上的 TD/MC 预测损失和动作梯度稳定性。

---

#### 第 2 位【次可能｜类别三（方法本身在接触闭环 + 跨任务统一加噪协议下的局限）】：Square 400 步接触闭环存在强非光滑成败跳变，且只看符号的夹爪通道占据 `21%–44%` 白化响应能量却在 `>99%` 步数物理零效应，严重稀释有效探索与更新维度

- **机制说明**：
  1. **死区通道吃掉近四成子空间与得分能量**：已核实 `panda_gripper.py:56` 执行 `self.speed * np.sign(action)`。按 `PLAN.md` 跨任务统一配置，通道 6（夹爪，`std ≈ 1.0`）不设掩码。实测 `sigma_0.035/rmpi` 中通道 6 占去 **`38.14%`** 的白化响应能量（`M2/timing/rmpi` 与 `es_lowdim` 中达 **`42.39%`–`44.49%`**），但 `gripper_sign_flip_rate` 仅 **`0.09%`**（$\sigma=0.07$ 时也仅 `0.2%–1.0%`）。这意味着在 `99%–99.9%` 的时间步上，通道 6 的外加噪声 $\epsilon_{t,k,6}$ 对物理仿真轨迹的影响**严格为零**（真实导数恒为 0），却在二维方向构造 $P$、响应矩阵 $A$ 和得分内积 $S_t^\top \epsilon_t$ 中占据了约 `35%–40%` 的权重，相当于持续向二维梯度估计器注入高权重纯白噪声。
  2. **闭环接触敏感性与平滑目标偏移（`THEORY.md` §5）**：`THEORY.md` §5 指出碰撞或硬阈值在确定性闭环中会破坏期望梯度的平滑性，甚至出现带噪平滑目标导数与干净部署导数反号。Square 包含套取方形螺母与精密对孔插入，实测干净策略权重仅移动 `action_rms ≈ 0.0015`（物理量 `< 0.5 mm`），相邻两次 5 万步评估在 200 个确定性场景中就有 **`33–40` 个场景**翻转成败；同时外加探索噪声越大，在线成功率跌得越厉害（`es_lowdim` 在线成功率：$\sigma=0.035$ 为 `38.06%` → $\sigma=0.070$ 为 `34.98%` → $\sigma=0.140$ 跌至 **`27.17%`**），说明外加扰动分布下的成功边界可能显著偏离干净部署边界。
- **支持的证据（事实）**：
  - `third_party/.../robosuite/models/grippers/panda_gripper.py:56`（`np.sign(action)`）；
  - `/tmp/rmpi_recheck_M3_r3/analyze_live_runs.out`：各运行 `whitened_energy_share[6] = 0.212–0.445`、`gripper_sign_flip_rate = 0.0005–0.0215`；相邻评估场景翻转均值 `33.3–39.4 / 200`（而同权重重复评估翻转数为 `0 / 200`）；`es_lowdim` 三档 $\sigma$ 在线成功率单调下降 `10.9` 个百分点。
- **反对的证据（事实）**：
  - 文献中同样在动作/流空间加高斯探索的在线 RL 方法（如 `DPPO`、`ReinFlow`、`FPO++`）在图像版 Square 上未对夹爪做特殊掩码也能从 ~30% 提升到 ~75%，说明夹爪死区和接触非光滑虽会降低信噪比，但并非不可逾越的物理死结；
  - `es_lowdim` 不使用逐块动作白噪声 $\epsilon_{t,k,6}$ 做得分乘积（只用回合级二维 $z_e$），不会受到动作端通道 6 白噪声得分项的直接污染，但其三条曲线同样没有明显上升。
- **能区分它们的最便宜检验**：
  - 仅作为离线/短程机制诊断（不改正式跨任务协议）：在单种子上跑一次 10 万步诊断对照，将通道 6 的外加探索与梯度投影临时置零（仅测连续位姿通道 0–5），观察 `first_derivative` 的 $t$ 统计量和 `snr_proxy` 是否显著脱离零信号分布（单卡 ~8 分钟）。

---

#### 第 3 位【中等可能｜类别二（可训练参数范围或交互预算不足）】：仅训练共享速度网络最后一层 `mlp.6`（`114,800` 参数）在 10 步 Euler 流中的状态条件表达能力受限，或 100 万步预算相对外部基线偏短

- **机制说明**：
  - 速度网络由 3 层 1024 宽 Mish MLP（约 `3.4M` 参数）和 ViT 组成，10 个流时间步共用同一线性输出头 `mlp.6`。实测随机与评论家方向上 `||J_last p|| / ||J_full p|| ≈ 0.127–0.143`、余弦 `0.78–0.88`，说明改动 `mlp.6` 会在前 9 个流步骤被强烈放大和耦合；仅改最后一层线性投影，难以在不扰动抓取接近段的前提下仅针对插孔接触瞬间做非线性局部修正；
  - 同时，`Docs/PLAN.md` §M5 已注明 `FPO++`、`DPPO` 在 Square 上的原版训练预算为 **800 万环境步** 且训练整个流网络，当前 100 万步仅为其 `1/8`。
- **支持的证据（事实）**：
  - `/tmp/rmpi_recheck_M3_r3/verify_math_and_adapter.out` 与 `analyze_live_runs.out`：`j_last/j ≈ 0.13–0.14`；在 $\sigma=0.035$ 下跑完 100 万步后，`\|\theta_{\mathrm{end}}-\theta_0\|_2 / \|\theta_0\|_2` 仅 `0.038%–0.094%`，探针批净干净动作变化 `RMS` 仅 `0.0070–0.0180`（折合 XYZ 环境动作量程仅 `0.2%–0.5%`）。
- **反对的证据（事实）**：
  - **关键反证**：在已跑完 100 万步的 `sigma_0.140/es_lowdim` 中，净干净动作位移 `RMS` 已达 **`0.0746`**（足以使 `135/200` 个评估场景发生过成败翻转，说明 `mlp.6` 完全有能力大幅改变闭环行为！），但评估成功率依然从 `72/200` 走到 `65/200`（训练后 20 次均值 `72.30/200`，AUC `0.3625`）。这证明当前不上升的首要瓶颈**不是“步长太小或 `mlp.6` 改不动动作”，而是更新方向没有指向高回报区域**。
- **能区分它们的最便宜检验**：
  1. 先看第二阶段 `sfg`（同样只训 `mlp.6`，但每环境步更新 1 次、每回合提交 $\delta=0.01$）：若 `sfg` 能显著提升，即直接证伪“`mlp.6` 表达能力不够”；
  2. 若修正评论家过拟合后仍卡在平台，再跑 1 个单种子短程对照放开 `mlp.0/2/4/6` 全层（或 MLP LoRA），比较 `20–30` 万步斜率。

---

## 4. 逐项核对

### A. RMPI 训练实现的深入核对

#### A.1 每一环实现正确性核对
- **结论**：**全部正确**（事实，源码逐式对照 + `/tmp/rmpi_recheck_M3_r3/verify_math_and_adapter.py` CPU 实测全部通过）。
- **逐环依据**：
  1. **动作归一化空间与展平顺序**：`fpo_policy.py:187-241` 在 `MEAN_STD` 归一化空间（反归一化 `to_env` 之前、无策略内截断）输出 `[B, 16, 7]`，展平恒为行优先 `(t=0..15, c=0..6)`；与 `FlowMatchingMLPModel.forward`、`ActionView(0, 16, 0..6)`、`CriticBundle._q_input`、`matched.match_covariance` 及 `shared_time_law`（`kron(ones(16,16)/16, eye(7))`）完全一致。实测 `buffer_action.std` 为 `[0.2821, 0.2310, 0.2645, 0.0281, 0.0562, 0.1062, 0.9998]`。
  2. **探索噪声协方差**：`matched.py:24-63` 在 `float64` 下计算 $H_0 = \frac{1}{ND}\sum_i R_i^\top R_i + \lambda I_r$ 与 $A = \frac{1}{N}\sum_i R_i H_0^{-1} R_i^\top$，注水求解 $c_j = \max(f, \alpha\sqrt{a_j})$。实测 $\operatorname{tr}(C)=112.000000$、$\lambda_{\min}(C)=0.25$、`root @ inverse = I` 最大误差 `7.15e-7`、KKT 最优性相对误差 `1.78e-7`。
  3. **回报、折扣权重与截断处理**：`data.py:45-84`、`policy_update.py:98-122` 按原始环境步计算块内奖励 $r^{(\ell)} = \sum_{k<\ell}\gamma^k r_{T+k}$、权重 $w_t = \gamma^{T_t}$ 及策略有限时域回报 $G_t$（成功与 400 步超时均不 bootstrap）；`critics.py:134` 与 `sfg.py:194-202` 的半马尔可夫 TD 目标仅在 `success=True` 终止、在 400 步超时用无自动重置的真实第 400 步末态观测 `next_obs` bootstrap。块中途成功（$\ell < 16$）时保留完整 16 步 `base` 与 `eps` 计算得分，20 万次蒙特卡洛检验确认对真实回报导数无偏。
  4. **评论家目标与输入、优势与响应估计**：`Q` 训练输入 `replay.requests()`（加噪后归一化 112 维请求）、下一动作 `u'`（干净归一化 112 维请求）与 `writer_basis` 求导点 `base` 坐标完全一致；`train.py:420-436` 严格在采集本轮新轨迹之前只用旧回放训练并冻结 `Q1, Q2, V`，`V` 输入含已过时间比例 `elapsed/400`，确保 $b_t = V(o_t, T_t/400)$ 与本轮 $\epsilon_t$ 条件独立无偏。
  5. **更新方向符号和尺度、提案校准、上限、`halvings`、拒绝规则**：`rmpi.py:205-256` 用局部 VJP 提 $\bar{p}_j = B v_j / \|B v_j\|_2$、全链 JVP 测 $\bar{r}_j = J\bar{p}_j$ 并除以 $\mathrm{RMS}(\bar{r}_j)$，残差接近零时回退双评论家分歧正交分量；`calibrated.py:44-148` 正确计算上升梯度 $g = \frac{1}{n}\sum_e \sum_{t\in e} w_t(G_t-b_t)S_t^\top\epsilon_t$、轨迹间离散度 $V$（分母 $n(n-1)$）、步长 $c = z\sqrt{\frac{2\kappa E}{(E+V)z^\top F z}}$；`common.py:30-55` 经上下文管理器将 `action_rms_aim=0.99` 准确注入 `Block.finish -> calibrate`（实测 `aim=0.99` 时线性步长精确瞄准 `0.9900 * cap`）；至多减半 3 次（共 4 次重放检查）逐一核对 `action_rms <= cap*(1+1e-6)`、条件 KL `<= kl*(1+1e-6)` 和 `actual >= 0.5*pred > 0`。
  6. **参数写回与公共随机数**：采集、评估、`u'`、检查点快照全部通过函数式参数读取最新 `method.theta`；`crn.py` 按 `(train_seed, round_idx, env_idx, stream)` 独立派生场景、`eps_bank[25,16,7]`、`z_bank[2]`，互不串扰且避开三段保留种子区间。

#### A.2 现有曲线与检查点轨迹说明了什么
基于 `23:02` 快照的 `metrics.jsonl`、`eval.jsonl` 与全部 `theta_step_*.safetensors`（详见 `/tmp/rmpi_recheck_M3_r3/analyze_live_runs.out` 与 `fast_check_latest_and_fix.out`）：

| 运行（种子 100，开发集起点 `72/200 = 0.360`） | 进度 / 轮数 | 接受率（`calls=1`） | 每轮 `action_rms` 均值（占上限比） | 决定步长的上限 | `snr_proxy` 均值 / 中位数 | `first_deriv > 0` 占比（$t$ 值） | 净权重位移 / $\sqrt{\sum\|d_k\|^2}$（随机游走=1） | 探针批最终净动作 `RMS` | 在线成功率（前/后半程） | 1M 步 `AUC` / 末次评估 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `0.035 es_lowdim` | 完成（96 轮） | `96/96`（100%） | `0.001577`（**97.3%**） | 动作 RMS 上限（96.9% 轮缩放） | `1.18 / 0.97` | `59.4%`（`+1.62`） | `0.874`（余弦 `-0.15`） | `0.0180` | `37.8% / 38.3%` | **`0.3648`** / `65/200` |
| `0.035 rmpi` | 完成（96 轮） | `80/80`*（100%） | `0.001480`（**91.3%**） | 动作 RMS 上限为主（78.7% 轮缩放） | `1.08 / 0.67` | `46.3%`（`-1.13`） | `1.305`（余弦 `+0.10`） | `0.0135` | `38.4% / 39.2%` | **`0.3516`** / `72/200` |
| `0.035 rmpi_iso` | 完成（96 轮） | `83/83`*（100%） | `0.000912`（**56.3%**） | KL + $V$ 方差收缩（0% 触及上限） | `0.85 / 0.59` | `59.0%`（`-0.09`） | `1.052`（余弦 `-0.03`） | `0.0074` | `38.5% / 38.3%` | **`0.3693`** / `70/200` |
| `0.035 rmpi_shared` | `99.9` 万步 | `76/76`*（100%） | `0.000696`（**43.0%**） | KL + $V$ 收缩 + 高 Fisher（`trace=1.72`） | `0.93 / 0.65` | `55.3%`（`+0.95`） | `1.052`（余弦 `-0.10`） | `0.0070` | `37.9% / 39.8%` | `~0.365` / `79/200` |
| `0.070 es_lowdim` | 完成（95 轮） | `95/95`（100%） | `0.003188`（**98.4%**） | 动作 RMS 上限（98.9% 轮缩放） | `0.88 / 0.65` | `60.0%`（`+2.03`） | `1.157`（余弦 `+0.09`） | `0.0355` | `34.3% / 35.7%` | **`0.3767`** / `83/200` |
| `0.140 es_lowdim` | 完成（92 轮） | `92/92`（98.9% 一次） | `0.006283`（**96.9%**） | 动作 RMS 上限（96.7% 轮缩放） | `1.24 / 0.92` | `53.3%`（`+0.86`） | `1.251`（余弦 `+0.02`） | `0.0746` | `27.3% / 27.1%` | **`0.3625`** / `65/200` |

（注：带 `*` 行的细项统计采自 `80–88` 万步快照，`AUC` 与末次评估取自 `23:02` 完成快照。）

1. **每轮走了多大、由哪项上限决定、累计如何移动**：
   - `parameter_rms = 0.01` 从未接近触发（最大单轮参数 RMS 仅 `4e-6` 至 `4.3e-5`，不到上限的 `0.5%`）；回溯减半在 `522` 个训练轮中仅触发 `1` 次、拒绝 `0` 次；
   - `es_lowdim`（二维参数 KL 远宽松于 112 维动作上限）和 `rmpi`（`trace_ratio ≈ 0.084` 使动作端 Fisher 缩小约 `12` 倍）主要由 **`action_rms_cap`（`0.99×` 瞄准值）** 决定步长；`rmpi_iso` 与 `rmpi_shared` 则在触及动作上限前就被 **KL 预算 $\times \sqrt{E/(E+V)}$ 方差收缩** 截住（`scale恒=1.0`），实际步幅仅上限的 `56%` 和 `43%`；
   - 累计移动既**不是沿固定方向线性累积**，也**不是正负来回抵消**，而是典型的**无偏随机游走**：净位移与分段步长平方和根之比全部落在 `0.87–1.31`（随机游走理论值 `1.0`），相邻 5 万步权重位移余弦均值接近 `0`。累计净参数改变量占 $\|\theta_0\|_2$（`16.19`）的 `0.04%–0.46%`，探针批净动作改变量 `RMS` 为 `0.0070`（$\sigma=0.035$ `rmpi_shared`）至 `0.0746`（$\sigma=0.140$ `es_lowdim`）。
2. **评论家学到了什么、更新方向信噪比如何**：
   - `Q` 和 `V` 在训练集上把损失压到了 `1e-5–1e-3`（严重过拟合记忆回放状态，见 **Q1**），但**没有学出可靠的样本外动作改进方向**：`first_derivative` 符号接近 50/50（仅 `0.070 es_lowdim` 有 `60%` 正号、`t=+2.03` 的微弱正偏），`snr_proxy` 分布与零信号噪声一致。
3. **采集在线成功率与评估成功率趋势，及评估噪声下的分辨能力**：
   - **趋势**：各运行的在线采集成功率前、后半程完全持平（无学习爬升），且随 $\sigma$ 增大显著下跌（`38.1% → 35.0% → 27.2%`）；干净评估成功率全部围绕初始值 `72/200 (36.0%)` 上下随机波动（各运行训练后 20 次均值落在 `70.2/200` 至 `75.7/200` 之间，无单调上升趋势）。
   - **评估噪声与分辨力**：同权重下评估完全确定（`0/200` 翻转），但策略微小游走即可使每两次评估间平均翻转 `33–40 / 200` 个边界场景（相对第 0 步平均不一致场景数 $N_{01}+N_{10} \approx 32\text{--}44$）。因此在**单种子开发集**上：
     - **单次 200 场景评估**相对第 0 步的配对标准误为 $\frac{\sqrt{N_{01}+N_{10}}}{200} \approx \mathbf{2.8\text{--}3.3\text{ 个百分点}}$（`5.7–6.6` 个场景），单点出现 `72 ± 11`（即 `61` 到 `83`，恰与实测极值 `63` 和 `83` 完全吻合！）纯属随机游走引发的边界翻转噪声，单点需 **`>= 6.5` 个百分点（`>= 13` 个场景）** 才超出 $2\sigma$ 噪声带；
     - **100 万步归一化 `AUC`**（21 个时点平均）：实测 6 条无提升曲线间的样本标准差为 **`0.89` 个百分点**（两曲线配对差值的噪声底为 $\sqrt{2}\times 0.89 = \mathbf{1.25\text{ 个百分点}}$），因此在单开发种子上 `AUC` 需提升至少 **`2.5–3.0` 个百分点** 才能可靠区分于零漂移（而 `PLAN.md` 选参设定的 `1.0` 个百分点默认保持门槛恰好能过滤一部分噪声波动，但仍处于 1 倍配对标准误量级）。

#### A.3 曲线没有明显上升的原因分析
详见上文 **第 3 节**。

#### A.4 其他四个第一阶段方法与 `rmpi` 之间的公平性核对
- **结论**：**除各自方法定义本身带来的固有机制差异（见 Q4）外，不存在任何工程或协议上的不公平差别**（事实）。
- **依据**：同一 `(seed, sigma)` 下，5 个方法共享完全相同的可训练参数 `mlp.6`（`114,800` 维）、冻结视觉编码精度（`cudnn.allow_tf32=True`、`matmul.allow_tf32=False`）、`ξ=0`、3 轮各向同性暖启动轨迹、训练场景种子序列、`eps_bank`（ES 用 `z_bank` 且预测动作扰动 RMS 精确对齐 $\sigma$）、有限时域回报/超时 TD bootstrap 口径、`CriticBundle` 初始权重与更新步数、`action_rms_aim=0.99`、100 万环境步总预算（含暖启动）及开发评估集与 `trapezoid_auc` 计算公式。

---

### B. r5、r6 脚本修改核对（`git diff 81e37bd 2632492`）

#### B.1 上一轮提出的 P1–P3 是否均已正确解决、有无引入新问题
- **结论**：**P1、P2、P3 的核心缺陷均已正确解决**，三个单元测试集共 `13 + 16 + 20 = 49` 项测试在纯 CPU 下全部通过；仅在 `m3_concurrency.py` 新增的 100 万步推算函数中发现两处公式/回退口径偏差（已列为 **Q2**）。
- **逐项依据（事实）**：
  - **P1（`scripts/m3_concurrency.py`）**：新增第一段 `solo_sfg` 作为同次运行基准（r1 仅列作参考）；伴跑被停时以 `phase == "train"` 行数对比 `max_rounds`（r6 已修复 r5 按 `round` 编号误判的 bug），将未完成训练轮尾段 `[last_event_t, stop_t]` 计入 `busy` 且不混入完整轮均值；第三段主测固定 `main_3e-6`（种子 100，2 轮），伴跑支持 `--companion-lr/--companion-seed`（最多 4 轮，主测完即停，每 `0.2 s` 轮询准确记录提前退出时刻 `companion_exit_t`）；暖启动评论家按 `>= 90%` 重叠率计入；`stop_process_tree` 回收直接子进程消除僵尸进程 30 秒空等；`PROTOCOL="r5"` 防止误跳过旧结果。新引入的 `estimate_1m_seconds` 存在 **Q2** 所述两处推算偏差。
  - **P2（`scripts/m3_run_queue.py`）**：调整顺序为先 `wait_for_resources`、再拿不可继承（`O_CLOEXEC`）的全局 `startup.lock` 复查资源、再 `try_sfg_slot` 与 `claim_job`、启动后等待最多 60 秒（提前退出即放行）再释放 `startup.lock`，彻底消除多窗口同时粘贴的资源检查 TOCTOU 与单卡缺显存持锁阻塞他卡接管的问题；`read_json_dict` 安全处理空文件、截断 JSON、非字典与权限错误并重跑；锁文件名与 `flock` 方式与正在运行的 `81e37bd` 工作进程完全兼容。
  - **P3.1（`scripts/m3_select.py`）**：`collect_phase2`（第 303–308 行）已强制纳入同一 $\sigma$ 的 `phase1/sigma_<tag>/rmpi` 目录做第 0 步评估与首轮暖启动逐位比对，只剩 1 个未淘汰学习率时同样执行，该参照目录缺失时报错退出。（P3.2 `memory_bytes()` 按 `M3_review_r6.md` 裁决暂缓至第一阶段结束后。）

#### B.2 `scripts/m3_select.py` 明早跑完后是否会误报错或误选
- **结论**：**使用 `--phase 1` 调用时不会误报错，也不会误选**（事实）。
- **依据（事实，`/tmp/rmpi_recheck_M3_r3/verify_b_and_c.py` 实测）**：
  1. 直接读取当前 `runs/M3/dev/phase1/` 已产出的 **8 个真实运行目录**（横跨 GPU0 与 GPU1）：`m3_check_start` 校验确认全部 8 个目录的第 0 步 `eval.jsonl`（`72/200`，200 个场景的 `lengths` 与 `success_flags`）**逐位相等**，同一 $\sigma=0.035$ 下 4 个方法的首轮 `warmup` 统计量**逐位相等**；已完成的 3 个 `es_lowdim` 与刚完成的 `rmpi`、`rmpi_iso` 的 `config.json` 和 `summary.json` 全部通过 `validate_run` 严格字段校验。
  2. 以真实 `runs/M3/dev/phase1/` 的 `config.json`、`eval.jsonl`、`metrics.jsonl`、`summary.json` 模板在 `/tmp/rmpi_recheck_M3_r3/real_15_test/` 构造完整 15 份数据实测 CLI：
     - 平坦实测得分（各 $\sigma$ 均值差距 `< 0.01`）下，`m3_select.py --phase 1` 退出码 `0`，按 1 个百分点规则正确选出默认值 `0.07` 并写入 `selection_phase1.json` 与 `selection.json`；
     - $\sigma=0.035$ 均值高出 $\sigma=0.070$ `1.02` 个百分点（及边界 `1.00` 个百分点）时，正确选出 `0.035`；
     - 唯一操作注意点（**Q5.1**）：明早第一阶段跑完时必须按 `M3_review_r8.md` §4 所写加 `--phase 1`（若不加参数，默认 `--phase both` 会因第二阶段尚未运行而报 `phase 2 selection failed` 退出码 `1`，但不会损坏或误写 `configs/m4_square.yaml`）。

#### B.3 `scripts/m3_concurrency.py` 四段测速统计口径与 100 万步推算公式是否可靠
- **结论**：**四段测速的重叠轮次筛选、分项慢化比及整卡显存/主机 PSS 峰值统计口径可靠，足以回答“一张卡能否放两个 SFG / 一个 SFG 加一个其他方法”；但 `estimate_1m_seconds` 的 100 万步时长推算公式存在 Q2 所述两处不可靠之处**（事实）。
- **依据（事实）**：
  - 四段设计（`solo_sfg`、`solo_rmpi`、`sfg_rmpi`、`sfg_sfg`）采用同次会话实测 `solo_sfg` 与 `solo_rmpi` 作分母，排除了 `rmpi` 首训轮额外 `2000` 步评论家预热，对伴跑未完成尾段与提前退出均做了准确时间戳处理，解决了上一轮 P1 的全部误删轮次问题；
  - 推算公式的问题见 **Q2**（`sfg_rmpi_rmpi` 用全轮慢化比代替 GPU 慢化比导致低估约数分钟至十余分钟；`warmup_critic` 重叠 `< 90%` 或无重叠训练轮时静默回退 `1.0×`；`sfg` 的 `proj_s` 未乘慢化比）。建议在跑正式 F4 前修补这几行，或在解读 F4 报告时直接按实测分项慢化比手算核对。

---

### C. M4 正式实验的准备

#### C.1 去留判断标准是否明确可执行；3 种子 × 200 场景能分辨多大的方法差距
- **标准评估（事实）**：`Docs/PLAN.md` 与 `BENCHMARKS.md` 给出了清晰的定性研究原则（若相对冻结无改善、或固定共享偏移/低维 ES 已能完全解释收益，则暂停扩大规模或调整论文主张），但**尚未成为可直接机械执行的 M4 量化判决规则**（缺具体百分点门槛、缺“优于冻结但持平 ES/各向同性”与“全部持平冻结”的分档处理、缺 3 种子统计检验口径约定、且 `BENCHMARKS.md` §3.4 的配对重采样区间在 3 种子下有 25% 零假设假阳性退化，见 **Q3.4**）。
- **分辨力定量计算（事实，基于在跑实测方差与 50 万次非中心 $t$ 模拟）**：
  - 设两方法在种子 $s \in \{0,1,2\}$ 上的配对指标差为 $d_s$，真实差值标准差为 $\sigma_d$。在 $S=3$（$\mathrm{df}=2$，双侧 $\alpha=0.05$，$t_{0.975,2}=4.3027$）下：
    - 样本 95% 配对 $t$ 置信区间半宽为 **$\frac{4.3027}{\sqrt{3}} s_d = 2.484 \, s_d$**；
    - 达到 **80% 统计检验力**（双侧 95% 区间严格排除 0 且方向正确）所需的真实方法差距（MDE）为 **$\Delta_{80\%} = 3.267 \, \sigma_d$**（若在 M5 增至 $S=5, \mathrm{df}=4$，乘子几乎减半为 **$1.681 \, \sigma_d$**）。
  - 代入本次实测的 Square 200 场景方差分量：
    1. **归一化曲线面积 `AUC`（主指标，21 次评估平均）**：实测 6 条无提升长程运行间的单运行 `AUC` 标准差为 `0.89` 个百分点，仅由轨迹边界场景翻转造成的配对噪声底即为 $\sqrt{2}\times 0.89 = \mathbf{1.25}$ 个百分点；计入不同训练种子间的真实学习波动后，$\sigma_{d,\mathrm{AUC}} \approx \mathbf{1.3\text{--}2.5}$ 个百分点（对比静止的 `frozen` 时为 $\mathbf{0.9\text{--}1.8}$ 个百分点）。因此 **3 种子 M4 在 `AUC` 上的 95% $t$ 区间半宽约为 $\pm 3.2\text{ 至 }\pm 6.2$ 个百分点，80% 检验力可分辨的方法差距为 `4.2–8.2` 个百分点**（对比 `frozen` 为 **`2.9–5.9` 个百分点**）。像小实验四步流组 `+2.14` 个百分点的微弱优势，3 种子 M4 无法在统计上分辨。
    2. **最终固定时点成功率（单次 200 场景评估）**：仅两次运行间约 `40/200` 个不一致边界场景带来的配对评估标准误就达 $\frac{\sqrt{40}}{200} = \mathbf{3.16}$ 个百分点，计入种子间波动后 $\sigma_{d,\mathrm{final}} \approx \mathbf{3.5\text{--}5.0}$ 个百分点。因此 **3 种子 M4 在最终成功率上的 95% $t$ 区间半宽约为 $\pm 8.7\text{ 至 }\pm 12.4$ 个百分点，80% 检验力需要 `11.4–16.3` 个百分点的巨大差距才能可靠分辨**——M4 去留判断必须以 `AUC` 为主，绝不能单看末次评估点。

#### C.2 7 个方法正式运行所需组件齐备度与缺失清单
- **已齐备项（事实）**：
  - 7 个方法的训练入口 `rmpi_square.train`、配置模板 `configs/m3_square.yaml` 与 `m3_select.write_m4_config` 生成逻辑；
  - 正式评估集 `eval_set: formal`（种子 `10,000,000–10,000,199`，与开发集、补位集及种子 `0, 1, 2` 训练场景零碰撞，起点 `94/200 = 47.0%` 跨 7 方法与双卡逐位一致）；
  - 单作业异常捕获、`NonFiniteError` 熔断写 `failure.json` 与启动前旧产物清理。
- **M4 启动前仍缺失的清单**：
  1. **M3 剩余流程产物**：第一阶段跑完并运行 `m3_select.py --phase 1` 选定 $\sigma$；完成 `--quick` 与正式 F4 同卡测速；若 $\sigma \ne 0.07$ 先用 `m3_make_dev_configs.py --phase 2 --sigma <σ>` 生成配置，跑完第二阶段 3 个 SFG 学习率并生成冻结的 `configs/m4_square.yaml`，记入 `Docs/PLAN.md`。
  2. **M4 共享作业池队列脚本**（如 `scripts/m4_run_queue.py`，覆盖种子 `0, 1, 2` × 6 个训练方法 + `frozen`，继承 `startup.lock` 与每卡 SFG 名额锁）。
  3. **按种子分组的起点核对**（升级 `scripts/m3_check_start.py`：跨全部 M4 运行比对第 0 步 `eval.jsonl`，仅在同一 `(seed, sigma)` 内比对首轮 `warmup`，跳过 `frozen` 的 `warmup`）。
  4. **正式种子发散与失败统计细则**（若 M4 某正式种子上 SFG 触发 `non_finite` 写出 `failure.json`，如何在 3 种子配对表中处理）及 `train.py` 原子写 JSON / `memory_bytes()` 小修。
  5. **M4 汇总报告脚本与预先锁定的去留判决规则**（输出 `PLAN.md` 规定的全部指标与配对差值，并明确是否需要额外实现 `BENCHMARKS.md` §2 的离线四组方向探针）。

#### C.3 如果第一阶段结束后各方法在三个 $\sigma$ 上都没有明显提升，进入 M4 是否合理？建议先做什么？
- **结论**：**直接进入 M4 不合理**（但应先把成本极低且能提供关键归因证据的 **第二阶段 3 个 SFG 运行** 跑完，或至少跑完默认 `lr=3e-6` 的 1 个 SFG 运行，再在进入 M4 前暂停）。
- **理由**：
  - M4 需要跑 `19` 个 100 万步正式作业（双卡约 `35–45` 小时算力），其目的是在正式评估集和 3 个独立种子上检验“开发集上已观察到的有效机制能否稳健复现并胜过对照”。如果第一阶段 5 个方法 × 3 个 $\sigma$ 共 15 个 100 万步运行**全部平躺在起点附近**，按形式规则选出默认 $\sigma=0.07$ 后直接盲跑 M4，大概率只是把“5 个方法全部持平冻结策略”的零结果再昂贵地重复 3 遍（且还会污染宝贵的 3 个正式种子与正式评估集，若事后改算法再重跑正式种子会破坏预注册严谨性！）。
- **建议在进入 M4 前按成本从低到高先做以下 3 步诊断（均只在开发种子 100 / 开发评估集上进行，不触碰正式评估集和正式种子 0、1、2）**：
  1. **第一步（顺带利用第二阶段 SFG 作“直接 Q 梯度 + 大更新步数”判别器）**：观察 `fullchain_pg`（第一阶段已有）与 `sfg`（第二阶段 `3e-6/3e-7`）：
     - 若 `sfg` 明显上升而第一阶段 5 个方法不升：说明 `mlp.6` 完全够用，瓶颈在于 **$L \approx 20$ 步块终端奖励下 $n=30$ 轨迹级得分估计的方差太大**；
     - 若 `sfg`（`10` 头 `4×512` 评论家同样直连 `10,377` 维特征且每环境步更新 1 次！）与 `fullchain_pg` 也都不升：说明高维视觉特征下的评论家过拟合或 `mlp.6` 参数范围是共同瓶颈。
  2. **第二步（10 分钟离线评论家留出集检验 + 单种子评论家正则化试验）**：在已有回放或短采数据上测 `Q/V` 的留出回合样本外损失；将评论家与 `V` 改为**特征瓶颈降维（`10377 → 64`）+ 显式输入动作残差 `(u - base)/σ` + `AdamW weight_decay` + 大幅减少每轮更新步数（如 `30–50` 步）**，在种子 100 上跑一次 `rmpi` 观察 `first_derivative` 是否转为持续统计显著为正（`t > +3`）且曲线抬升。
  3. **第三步（若第二步 `first_derivative` 转正后仍受方差或表达限制，做两项单因素对照）**：① 把每轮轨迹数从 `n=30` 增至 `n=120`（分 4 波同步采集后再做 1 次演员更新，总环境步预算仍为 100 万步，但单次二维导数估计方差立降 $4$ 倍、计算开销反降！）；② 对照放开速度网络全部 3 层 MLP（或 LoRA）与诊断性屏蔽夹爪死区通道噪声，定位到底是信用分配样本量、输出头容量还是开关通道噪声锁死了上限。查明并经用户审批定稿后，再用干净的种子 `0, 1, 2` 启动 M4。

---

### 未检查到的部分说明

严格遵守本次复核第 1、4 节的安全限制，以下部分未在本次现场运行验证：
1. **依赖 GPU 或 MuJoCo 仿真的测试与脚本**：未运行 `tests/test_m1_adapter.py`、`tests/test_m2_core.py`、`tests/test_m2_env.py`、`tests/test_m3_{aim,evalset,failure,sfg}.py`，也未运行 `scripts/m3_concurrency.py`（含 `--quick`）、`m3_smoke.sh`、`m3_sfg_timing.py`；
2. **第一阶段尚未跑完的运行**：截至 `2026-12-21 23:02`，第一阶段 15 个运行中已完成 5 个（`sigma_{0.035,0.070,0.140}/es_lowdim`、`sigma_0.035/{rmpi,rmpi_iso}`）、在跑 3 个（`sigma_0.035/rmpi_shared` 已至 `99.9` 万步、`sigma_0.070/{rmpi,rmpi_iso}` 刚起步），其余 7 个（含全部 3 个 $\sigma$ 的 `fullchain_pg` 及 `sigma_0.140/{rmpi,rmpi_iso,rmpi_shared}`、`sigma_0.070/rmpi_shared`）尚待队列依次领取运行，因此尚未观察到 100 万步 `fullchain_pg` 在开发集上的实际曲线；
3. **在跑评论家网络权重**：`train.py` 检查点仅保存策略权重 `theta_step_*.safetensors`，不保存 `CriticBundle` 权重，因此对在跑评论家样本外泛化与动作梯度余弦的检验是通过在跑 `q_loss / v_loss / first_derivative / snr_proxy` 统计结合同架构 CPU 控制变量实验完成的。

---

## 5. 运行过的命令清单

所有命令均在仓库根目录 `/home/minashiki/RMPI` 下以只读方式执行，全程显式设置 `CUDA_VISIBLE_DEVICES=""`；Python 命令统一带环境变量：
```bash
CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 \
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/tests:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement
```

1. **查看代码、文档、配置、脚本与测试目录结构**
   ```bash
   CUDA_VISIBLE_DEVICES="" find Docs rmpi_square configs scripts tests -maxdepth 3 -not -path '*/.*' | sort
   ```
   - 退出码 `0`。

2. **创建指定临时目录 `/tmp/rmpi_recheck_M3_r3` 并只读列出 `runs/` 目录结构**
   ```bash
   CUDA_VISIBLE_DEVICES="" mkdir -p /tmp/rmpi_recheck_M3_r3 && CUDA_VISIBLE_DEVICES="" find runs -maxdepth 5 -not -name '*.pyc' | sort
   CUDA_VISIBLE_DEVICES="" find runs/M3/dev -maxdepth 4 | sort
   ```
   - 退出码 `0`。

3. **运行 CPU 数值一致性与零信号双蘸仿真验证脚本**
   ```bash
   CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/tests:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement ~/anaconda3/envs/RMPI/bin/python -B /tmp/rmpi_recheck_M3_r3/verify_math_and_adapter.py | tee /tmp/rmpi_recheck_M3_r3/verify_math_and_adapter.out
   ```
   - 退出码 `0`：验证 `ema_safetensors` 加载、归一化统计量、Euler/Sampler/局部与全链 JVP-VJP 伴随恒等式、SFG 截断反传、协方差 KKT 条件、共享时间噪声展平顺序、半马尔可夫回报/TD 与块中途终止得分无偏性、`finish_block` `action_rms_aim=0.99` 注入及零信号下预冻结二维基 vs `fullchain_pg` 的 `snr_proxy` 对比。

4. **运行在跑 `runs/M3/dev/phase1/` 与 `runs/M2/` 日志及 `.safetensors` 权重轨迹分析脚本**
   ```bash
   CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/tests:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement ~/anaconda3/envs/RMPI/bin/python -B /tmp/rmpi_recheck_M3_r3/analyze_live_runs.py | tee /tmp/rmpi_recheck_M3_r3/analyze_live_runs.out
   ```
   - 退出码 `0`：统计每轮步幅、上限触发比例、`snr_proxy`、`first_derivative`、`q_loss / v_loss`、逐通道白化响应能量占比、200 场景配对翻转矩阵及 `.safetensors` 权重/动作空间随机游走相干比。

5. **运行 `CriticBundle` 过拟合与动作梯度恢复余弦 CPU 对照实验，以及核实 Robosuite 夹爪 `format_action` 源码**
   ```bash
   CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/tests:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement ~/anaconda3/envs/RMPI/bin/python -B /tmp/rmpi_recheck_M3_r3/verify_critic_and_snr.py | tee /tmp/rmpi_recheck_M3_r3/verify_critic_and_snr.out
   CUDA_VISIBLE_DEVICES="" grep -rn "np.sign\|format_action" third_party/fpo-control/manipulation_experiments/thirdparty/robosuite/robosuite/models/grippers/ | head -n 30
   ```
   - 退出码均为 `0`（注：`verify_critic_and_snr.py` 在 4 核 CPU 上完成 `10377` 维 `CriticBundle` 2000 步训练耗时 12m11s，确认 `panda_gripper.py:56` 使用 `np.sign(action)` 且 `CriticBundle` 样本外 `∇_a Q` 恢复余弦仅 `+0.0052`）。

6. **查看 `tasks/` 记录清单与 `git diff 81e37bd 2632492`**
   ```bash
   CUDA_VISIBLE_DEVICES="" ls -1 tasks/ | sort
   CUDA_VISIBLE_DEVICES="" git diff --stat 81e37bd 2632492 && echo "=== COMMITS ===" && CUDA_VISIBLE_DEVICES="" git log --oneline -n 10
   CUDA_VISIBLE_DEVICES="" git diff 81e37bd 2632492 -- scripts/ > /tmp/rmpi_recheck_M3_r3/diff_scripts_r5_r6.patch && wc -l /tmp/rmpi_recheck_M3_r3/diff_scripts_r5_r6.patch
   ```
   - 退出码均为 `0`。

7. **运行 B/C 节真实格式 15 份数据选参验证、四段测速公式核验、3/5 种子检验力计算，以及允许运行的单元测试集**
   ```bash
   CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/tests:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement bash -c '
   PY=~/anaconda3/envs/RMPI/bin/python
   $PY -B /tmp/rmpi_recheck_M3_r3/verify_b_and_c.py | tee /tmp/rmpi_recheck_M3_r3/verify_b_and_c.out
   $PY -B tests/test_m3_select.py > /tmp/rmpi_recheck_M3_r3/test_m3_select.log 2>&1 && echo "test_m3_select: PASS"
   $PY -B tests/test_m3_concurrency.py > /tmp/rmpi_recheck_M3_r3/test_m3_concurrency.log 2>&1 && echo "test_m3_concurrency: PASS"
   $PY -B tests/test_m3_queue.py > /tmp/rmpi_recheck_M3_r3/test_m3_queue.log 2>&1 && echo "test_m3_queue: PASS"
   (cd Docs/response_matched_policy_improvement && $PY -B -m unittest discover -s checks -p "test_*.py") > /tmp/rmpi_recheck_M3_r3/ref_checks.log 2>&1 && echo "ref_checks: PASS"
   '
   CUDA_VISIBLE_DEVICES="" tail -n 5 /tmp/rmpi_recheck_M3_r3/test_m3_select.log /tmp/rmpi_recheck_M3_r3/test_m3_concurrency.log /tmp/rmpi_recheck_M3_r3/test_m3_queue.log /tmp/rmpi_recheck_M3_r3/ref_checks.log
   ```
   - 退出码均为 `0`：`verify_b_and_c.py` 全部通过；`test_m3_select` 13 项 OK、`test_m3_concurrency` 16 项 OK、`test_m3_queue` 20 项 OK、参考自检 32 项 OK。

8. **读取最新完成的第一阶段运行快照并运行轻度正则化残差评论家对照实验**
   ```bash
   CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/tests:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement ~/anaconda3/envs/RMPI/bin/python -B /tmp/rmpi_recheck_M3_r3/fast_check_latest_and_fix.py | tee /tmp/rmpi_recheck_M3_r3/fast_check_latest_and_fix.out
   ```
   - 退出码 `0`：耗时 `< 5 s`，确认 `sigma_0.035/{rmpi,rmpi_iso}` 已正常跑完 100 万步并转入 `sigma_0.070/{rmpi,rmpi_iso}`；同数据下 `80` 步轻度正则化残差评论家将 `∇_a Q` 恢复余弦从 `-0.0291` 提升至 `+0.4362`，`V` 测试集 MSE 从 `0.2177` 降至 `0.1882`。

9. **交付前工作区纯净度与在跑训练进程核对**
   ```bash
   CUDA_VISIBLE_DEVICES="" git status -s && CUDA_VISIBLE_DEVICES="" git diff --stat
   ```
   - 确认除新建 `tasks/M3_recheck_r3.md` 外无任何仓库文件被修改或新增，第一阶段 3 个工作进程与在跑训练作业未受任何干扰。
