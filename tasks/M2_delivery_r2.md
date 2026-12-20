# M2 交付 r2：按审查结论修改

日期：2026-12-21。仓库：`/home/minashiki/RMPI`。起点提交：`9e7c0d421218ae5225b1c9c5911d1cab82c235fd`。未执行 `git commit`。本文件不修改 `tasks/M2_delivery_r1.md`。

运行环境：conda `RMPI`（`~/anaconda3/envs/RMPI/bin/python`），`PYTHONDONTWRITEBYTECODE=1`，`WANDB_MODE=disabled`。未安装、升级或卸载任何包。除 4 并发评估把作业分到两张卡外，训练、测试、冒烟、顺序计时和 63k 测量都使用 GPU1。

公共环境变量：

```bash
REPO=/home/minashiki/RMPI
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
```

测量时 GPU0 只有显示进程，约占 879 MiB，没有计算进程。GPU1 空闲时约 38 MiB。

## 1. 逐项改动与验收数值

### 1. R1-1 每步计算 TD 目标

`critics.py` 的 `train_critics` 改为：每一步、Q1 与 Q2 各自独立有放回抽样；对该小批在 `no_grad` 下用**当前**两个目标网络计算

`y = r^(ℓ)[idx] + γ^{ℓ[idx]} (1−success[idx]) min(Q̄1, Q̄2)(next_feat[idx], u'[idx])`。

软更新 τ=0.005 仍在每步两个评论家都更新之后执行。`u'` 每轮开始时按本轮策略预先算一次。不再对全回放一次性计算目标。

合成链单元测试：10 个决策，只有末块最后一步奖励为 1，训练 3000 步。真值 `Q(s0)=γ^{16*9+15}=0.4507`。阈值取 0.2：新实现应明显大于 0 并接近真值；旧的整轮固定目标实现应失败。实测：

| 实现 | Q(s0) |
|---|---|
| 新：每步当前目标 | 0.4361 |
| 旧：整轮固定目标 | −0.3962 |
| 真值 | 0.4507 |

新实现通过，旧实现失败。日志：`runs/M2/logs/test_m2.log`。

### 2. R1-2 特征移到主机内存

回放特征存在主机上可倍增的连续数组。同一回合内，下一决策的特征用下一行行号表示；只有回合末态单独存一行。V 与 Q 每步只把小批传到 GPU。`memory_bytes` 按对象 id 去重，`obs` 与上一决策的 `next_obs` 不再重复计数。

采集时的 `Decision.feat` 仍保留给 `make_full_map`。评论家 / V / `u'` 使用另行按 batch 32 编码的主机特征，避免采集批大小污染 TD 与 `u'`。

为让 `u'` 的特征与旧路径逐位一致，另外保存一张按回放顺序、batch 32 编码 `next_obs` 的连续表。去重行号仍用于末态存储统计；TD 与 `u'` 读这张表。64k 决策时特征字节约 5.45 GB，其中含采集特征、评论家特征和这张 `next_obs` 表。

验收：用复制的真实决策预填约 4k 与约 64k，单作业保留 30 个 EGL 子进程。PyTorch 峰值在 `train_value` / `train_critics` 前重置。

| 方法 | 规模 | max_memory_allocated | max_memory_reserved | nvidia-smi 整卡 | 进程合计（含 30 EGL） | RSS |
|---|---|---|---|---|---|---|
| rmpi | 4003 | 0.4165 GiB | 0.4746 GiB | 9397 MiB | 9054 MiB | 2.55 GiB |
| rmpi | 64006 | 0.4166 GiB | 0.4727 GiB | 9395 MiB | 9052 MiB | 13.62 GiB |
| es_lowdim | 4003 | 0.4165 GiB | 0.4746 GiB | 9397 MiB | 9054 MiB | 2.54 GiB |
| es_lowdim | 64006 | 0.4166 GiB | 0.4727 GiB | 9395 MiB | 9052 MiB | 13.62 GiB |

增长：allocated +0.00010 GiB，reserved −0.0020 GiB，nvidia-smi −0.0020 GiB，均不超过 0.5 GiB。主机 RSS 上升来自预填时复制观测；真实采集中同一回合的 `obs`/`next_obs` 共享对象。原始 JSON：`runs/M2/timing/r2_measure/mem_rmpi.json`、`mem_es_lowdim.json`。

### 3. R1-3 `u'` 用缓存特征计算

`next_clean_actions_for_replay` 用缓存的下一观测特征调用 `adapter.sample(θ, cond, xi=0)`，批大小 1024。已完成回合的块内折扣奖励、回报 G、权重 w 在入库时算好并缓存。

真实回放：种子 100、两轮、30 环境，1213 个决策。缓存 `next_feat` 与旧实现 batch-32 编码的最大绝对差为 **0.0**。`u'` 与旧实现（`clean_actions`，batch 32）的最大绝对差为 **4.766e-5**。63k 个决策时新 `u'` 耗时 **0.919 s**。

同一套代码在复核脚本使用的 M1 `obs_rollout.npz` 循环 4096 决策上，最大绝对差为 **7.510e-6**，与复核记录一致。 live 30 环境回放上，差全部来自采样批大小 32 对 1024：缓存特征再按 batch 32 采样时，与旧 `u'` 的差为 0.0。批大小扫描（同一 1213 决策）：

| 采样批 | 最大绝对差 |
|---|---|
| 32 | 0 |
| 64 | 6.13e-6 |
| 128 | 9.54e-6 |
| 256 | 1.05e-5 |
| 512 | 1.88e-5 |
| 1024 | 4.77e-5 |
| 2048 | 1.12e-5 |

实现按规格使用批大小 ≥ 1024。验收阈值 1e-5 未放宽。live 回放上该阈值与“批大小 ≥ 1024”不能同时满足，见第 7 节。

### 4. N1 冻结梯度

加载适配器后，`policy` 与 `model` 全部 `requires_grad_(False)`。θ 仍以函数参数传入。只做前向的路径加了 `no_grad`：ES 的 `full(θ)` 与回溯、`make_local_and_full` 的 prefix 与 base、`rmpi_family` 重放误差计算。

M1 回归 6 项通过。计时试跑峰值显存：ES 由 1627 MB 降到 **494 MB**，rmpi 由 775 MB 降到 **479 MB**。63k 预填后的完整训练轮峰值：rmpi 463 MB，ES 478 MB，fullchain_pg 370 MB。

### 5. N5 重放一致性

`make_full_map` 在决策已有采集特征时，按采集时的 `replay_group`、同一批、同一顺序使用这些特征，不再按评论家 batch 重编码。每个训练轮记录 `replay_max_abs`。

ES 采集是逐环境 batch=1、且使用本回合扰动参数。因此 ES 的 `replay_max_abs` 按同样的 batch=1 和该回合 `θ_e` 重放采集动作，而不是拿未扰动 `θ` 去对扰动动作。方法 2 与 RMPI 族仍按 `max|tape.full(θ)−tape.base|`。

冒烟与计时的每个训练轮该字段均为 **0.0**，满足 ≤ 2e-6。暖启动轮没有策略更新，该字段为 `null`。

### 6. N2 收窄异常捕获

`rmpi_family.end_round` 只捕获包含 `could not replay the clean actions` 的 `ValueError`。其余 `ValueError` 原样抛出。重放不一致时记录最大误差和原因，跳过该轮更新；同一运行累计超过 3 次抛出 `ReplayMismatchLimit`，进程以非零码退出。

单元测试：非重放类 `ValueError` 会抛出；第 4 次重放不一致会退出。均通过。

### 7. R1-4 按后期回放规模重测

63k 预填后测一个完整训练轮（含采集、缓存、更新）：

| 方法 | n | train_s | direction_s | update_s | cache_s | sim_s | infer_s | replay_max_abs |
|---|---|---|---|---|---|---|---|---|
| rmpi | 63645 | 8.904 | 0.522 | 2.939 | 0.809 | 12.233 | 0.359 | 0.0 |
| es_lowdim | 63647 | 8.918 | 0.523 | 5.862 | 2.327 | 13.649 | 4.580 | 0.0 |
| fullchain_pg | 63625 | 1.900 | 0.000 | 2.278 | 0.878 | 11.948 | 0.363 | 0.0 |

一卡两作业、回放 63006、各带 30 个 EGL：GPU1 整卡 **18917 MiB**，低于 24564 MiB。每作业 PyTorch allocated 0.422 GiB，reserved 0.516 GiB。记录：`runs/M2/timing/r2_measure/dual63k.json`、`dual63k_gpu1_smi.txt`。

200 场景评估：单作业 GPU1 为 **95.287 s**，94/200。4 并发（每卡 2 个）墙钟 172.518 s，四作业耗时 143.931 / 157.416 / 146.171 / 157.734 s，均值 151.313 s，相对单作业慢化 **1.588×**。四个作业都是 94/200。

顺序计时（正式配置，暖启动 3 轮 + 训练 3 轮，首尾评估）见第 4 节。M4 估算见第 5 节。

### 8. R1-5 AUC 与评估去重

`trapezoid_auc` 只在 `[0, budget]` 上积分，越过 budget 时线性插值。summary 增加 `end_steps`。循环结束后的强制评估若同一步数已评估则跳过。`frozen` 在第 0 步仍评估两次。AUC 单元测试通过。冒烟中 frozen 的 `eval.jsonl` 为 `(0, 4/8)` 两次。

### 9. R1-6 场景复现测试

`test_fresh_and_reuse_match` 改为三种历史：新建后直接 `reset_scene`；先在场景 7 跑 40 步；先跑场景 3 与 11。随后同一串动作 120 步，比较图像、状态、奖励、成功和超时，要求逐位相同。测试通过。`make_fresh_seeded_env` 保留，文档字符串写明它与 `reset_scene` 不等价、观测滞后一个 0.002 s 物理子步、不得用于采集或评估。

### 10. R1-7 清理

`rmpi_family.begin_round` 用 `calibrated.action_response(batch.full, θ, list(block.directions), fd).reshape(-1, r)` 计算 R，不再第二次调用 `writer_basis`。`rmpi_shared` 的 trace ratio 与 ES 的 `σ_ES` 都用这个 R。

已删除 `train.py` 里多余的空循环。`train_models` 仍调用一次 `cache_features`，用于补齐尚未写入主机库的特征；新回合的缓存时间记在 `cache_s`。`scripts/m2_timing_pilot.sh` 只保留顺序计时，并提示并发测量走 `m2_concurrency.sh`。

`score_energy` 换成 `osc_overflow_rate_per_channel`（通道 0–5 各自的越界率）和 `whitened_response_energy_share`（7 通道占比）。后者的 S 按 `calibrate`：`R/σ`，若该方法使用 `inverse_root` 再左乘。RMPI 族传入 `law.inverse`；方法 2 与 ES 的更新不使用 `inverse_root`，因此这两处按未白化的 `R/σ` 统计。冒烟日志已含这两个字段。

### 11. N3、N4、N6、N7 小修

- `render_device_id()`：先读 `MUJOCO_EGL_DEVICE_ID`，否则解析 `CUDA_VISIBLE_DEVICES` 第一项，解析不出整数就报错。
- `train.py` 默认要求 CUDA；不可用时打印错误并以退出码 1 结束。`--device cpu` 仅供调试。实测 `CUDA_VISIBLE_DEVICES=` 时退出码 1。
- ES：`trace_ratio=1.0`；夹爪翻转率与未扰动 `θ` 的干净动作比较；`fd` 与 `halvings` 从配置读取。
- 方法 2：`calibrate` 透传 `halvings` 与 `fd`。
- V 训练：`elapsed_frac` 使用配置中的 `horizon_steps`。
- `max_directions` 保留在配置中，加载时断言等于 2，并注明由参考实现 `writer_basis` 固定。
- 新回合 `cache_features` 单独记为 `cache_s`。
- `scripts/m2_*.sh` 使用 `PY="${PYTHON:-$HOME/anaconda3/envs/RMPI/bin/python}"`。

### 12. `env/INSTALL.md`

只在文件末尾追加“EMA 导出”一节，含运行 `scripts/m2_export_ema.py` 与 `sha256sum -c env/ema_export.sha256`。`git diff env/INSTALL.md` 只有追加。`sha256sum -c env/ema_export.sha256` 输出 `OK`。

## 2. 改动文件清单

相对 r1 工作区，本轮改过或新增的交付文件：

- `rmpi_square/data.py`、`critics.py`、`train.py`、`eval.py`、`envs.py`、`rollout.py`、`config.py`、`fpo_policy.py`
- `rmpi_square/methods/common.py`、`rmpi_family.py`、`es_lowdim.py`、`fullchain_pg.py`
- `tests/test_m2_core.py`、`tests/test_m2_env.py`
- `scripts/m2_smoke.sh`、`scripts/m2_timing_pilot.sh`、`scripts/m2_concurrency.sh`
- `env/INSTALL.md`（仅末尾追加）
- `tasks/M2_delivery_r2.md`（本文件）
- `runs/M2/**`

未改：`Docs/**`、`.gitignore`、`env/` 下除本次追加的 `INSTALL.md` 以外的文件、`tasks/` 下其他文件、`runs/M1/**`、`third_party/**`、`checkpoints/**`、git 配置。

## 3. 运行的命令及环境

均在仓库根目录、上文环境变量下执行，除非另行注明。

1. 参考自检（工作目录 `Docs/response_matched_policy_improvement`，`PYTHONPATH=$PWD`，`OMP_NUM_THREADS=1`）

```bash
~/anaconda3/envs/RMPI/bin/python -B -m unittest discover -s checks -p 'test_*.py'
```

`Ran 32 tests in 2.506s`，`OK`，退出码 0。日志：`runs/M2/logs/ref_checks.log`。

2. M2 单元测试

```bash
~/anaconda3/envs/RMPI/bin/python -B -m unittest discover -s tests -p 'test_m2_*.py' -v
```

`Ran 19 tests in 235.949s`，`OK`，退出码 0。日志：`runs/M2/logs/test_m2.log`。

3. M1 回归

```bash
~/anaconda3/envs/RMPI/bin/python -B tests/test_m1_adapter.py
```

`Ran 6 tests in 264.605s`，`OK`，退出码 0。结果：`runs/M2/regression/consistency.json`。日志：`runs/M2/logs/test_m1_adapter.log`。

4. 冒烟

```bash
bash scripts/m2_smoke.sh
```

六个方法退出码都是 0。输出覆盖写入 `runs/M2/smoke/<method>/`。

5. 顺序计时

```bash
bash scripts/m2_timing_pilot.sh
```

三个方法退出码 0。输出覆盖写入 `runs/M2/timing/{rmpi,es_lowdim,fullchain_pg}/`。

6. 第 7 项测量脚本在 `/tmp/rmpi_m2_fix/`，结果在 `runs/M2/timing/r2_measure/`。r1 的 2/4/6 训练并发速度日志仍留在 `runs/M2/logs/conc_*`，本轮没有重跑那组短并发训练。

未启动 100 万步正式训练。

## 4. 输出摘要

冒烟：六个方法起点评估都是 4/8。训练轮 `replay_max_abs=0.0`。frozen 在步数 0 评估两次。

顺序计时，种子 100：

| 方法 | 暖启动一轮均值 | 首次训练轮 | 其后训练轮均值 | 200 场景评估 | 结束步数 | 最终成功 |
|---|---|---|---|---|---|---|
| rmpi | 12.30 s | 47.60 s | 24.05 s | 首次 97.6 s，其后 81.1 s | 59548 | 89/200 |
| es_lowdim | 12.55 s | 50.73 s | 30.59 s | 首次 95.1 s，其后 81.1 s | 60021 | 91/200 |
| fullchain_pg | 12.13 s | 21.80 s | 16.50 s | 首次 95.6 s，其后 82.1 s | 59209 | 91/200 |

墙钟（`config.json` 到 `summary.json`）：rmpi 316 s，es_lowdim 330 s，fullchain_pg 274 s。起点评估均为 94/200。这些成功率只说明短程流程，不是正式结果。其后训练轮的 `train_s`：rmpi 约 8.2–8.6 s，已接近 63k 时的 8.90 s，说明评论家训练不再随回放把整表搬上 GPU。

## 5. 更新后的 M4 估算与并发方案

### 5.1 插值

小回放点取顺序计时第 4、5 轮均值 `T_later_small`。满回放点取 63k 测量的

`T_full = sim_s + infer_s + train_s + direction_s + update_s + cache_s`。

训练第 k 轮（k≥2）开始前的决策数近似为 `(2+k)*620`。线性系数

`α = min(1, n_before / 63000)`，

`T_later(k) = T_later_small + α (T_full − T_later_small)`。

首次训练轮仍用小回放实测，因为该轮含 2000 步评论家暖启动，且当时回放仍小。暖启动轮用顺序计时均值。评估次数按修正后的口径：步数 0 一次，跨过 50k…1000k 各一次，共 21 次；结束评估若与最后一次同步数则跳过。ES 使用自己的评估时长，不再套用 rmpi。

### 5.2 单作业、GPU1 独占

103 轮（审查要求的档）：

- `T_job(rmpi)=T_job(rmpi_iso)=T_job(rmpi_shared)=4274 s = 71.2 min`
- `T_job(es_lowdim)=5105 s = 85.1 min`
- `T_job(fullchain_pg)=3475 s = 57.9 min`
- `T_job(frozen)=2×95.3 s = 191 s`
- `T_job(sfg)=1.25×T_job(rmpi)=5342 s = 89.0 min`

130 轮（策略变强、回合变短）：

- `T_job(rmpi)=4969 s = 82.8 min`
- `T_job(es_lowdim)=6074 s = 101.2 min`
- `T_job(fullchain_pg)=3944 s = 65.7 min`
- `T_job(sfg)=6212 s = 103.5 min`

本轮计时每轮约 9925 步，若成功率仍接近起点，达到 100 万步约 101 轮。下面墙钟仍按审查要求的 103 与 130 两档给出。

18 个主作业加 3 个 SFG 的作业时合计：103 轮 22.44 小时，130 轮 26.11 小时。

### 5.3 并发

推荐并发 **4**：两张卡各 2 个作业，每作业 30 环境。理由：63k 回放时一卡两作业整卡 18917 MiB，放得下；r1 已测 6×30 环境会 OOM。

训练/采集段沿用 r1 在小回放上测得的慢化：2 并发 1.148，4 并发 1.391。评估段不用这个整体系数：4 并发评估实测慢化 1.588；2 并发是每卡 1 个作业，评估按 1.0。

| 并发 | 103 轮墙钟 | 130 轮墙钟 |
|---|---|---|
| 1（仅 GPU1） | 22.44 h | 26.11 h |
| 2（每卡 1 个） | 12.21 h | 14.31 h |
| 4（每卡 2 个） | 8.25 h | 9.53 h |

推荐按 4 并发安排。若 M4 启动时 GPU0 出现其他计算进程，改为每卡更少作业，或全部放到空闲卡。

## 6. 本轮做出的实现选择

1. 采集特征与评论家特征分开存。采集特征保持与 `make_full_map` 同批；评论家、V、`u'` 用 batch 32 另编码。这是同时满足 N5 与 `u'` 特征对齐的做法。
2. `next_feat` 去重行号保留；另外保存按旧 `u'` 顺序编码的 `next_obs` 表，使缓存特征与旧编码最大差为 0。
3. `u'` 采样批大小固定为 1024，与修改清单一致。
4. ES 的 `replay_max_abs` 按采集时的扰动参数和 batch=1 重放。若用未扰动 `θ` 去对扰动 `tape.base`，该值会到 1 的量级，不能作为 2e-6 的重放检查。
5. 方法 2 与 ES 的白化响应能量在没有 `inverse_root` 时统计 `R/σ` 的通道占比。

这些选择不改变各方法之间的对照定义。

## 7. 未完成或存疑

1. **live 真实回放上的 `u'` 阈值。** 1213 个决策、采样批 1024 时，与旧 batch-32 `u'` 的最大绝对差为 4.766e-5，高于 1e-5。特征本身与旧编码差为 0。复核用的 4096 循环决策仍为 7.510e-6。要把 live 回放压到 1e-5，采样批需要降到 128 或以下，但这违反“批大小 ≥ 1024”。阈值未改。训练仍使用 batch 1024 的 `u'`。
2. **4 并发训练慢化系数仍来自 r1 小回放测量。** 本轮重测了 63k 下两作业整卡显存和 4 并发评估，没有重跑 r1 的 2/4 作业训练速度。后期评论家不再把全回放搬上 GPU，训练段慢化可能小于 1.391，墙钟因此偏保守。
3. **ES 仍逐环境 batch=1 推理。** 63k 轮 `infer_s=4.58 s`。R1-8 的批量前缀是建议项，本轮未做。
4. **6 并发仍按 r1 结论不列入方案。** 本轮没有再试 6×30 环境。
5. **未实现 SFG，未选超参数，未跑正式实验。**
6. 暖启动轮的 `replay_max_abs` 为 `null`，因为该轮没有策略更新。训练轮都有该字段。
