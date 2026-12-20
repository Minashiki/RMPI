# M2 交付 r1：共享训练框架与方法 1、2、4、5、6、7

日期：2026-12-21。仓库：`/home/minashiki/RMPI`。起点提交：`9e7c0d421218ae5225b1c9c5911d1cab82c235fd`。未执行 `git commit`。

运行环境一律为 conda `RMPI`（`~/anaconda3/envs/RMPI/bin/python`）。未安装、升级或卸载任何包。除 §4.3 并发测量按派发要求把作业分到两张卡外，训练、测试、冒烟和顺序计时都使用 GPU1。

公共环境变量：

```bash
REPO=/home/minashiki/RMPI
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
```

## 1. 新建与修改的文件

修改：

- `rmpi_square/fpo_policy.py`：增加 `source="ema_safetensors"` 加载路径、`apply_theta`、`snapshot_with_theta`。M1 的 `load_square_policy` / `load_adapter` 参数保持兼容。
- `tests/test_m1_adapter.py`：只把结果路径改为可配置，默认写到 `runs/M2/regression/consistency.json`。

新建：

- `scripts/m2_export_ema.py`、`scripts/m2_smoke.sh`、`scripts/m2_timing_pilot.sh`、`scripts/m2_concurrency.sh`
- `configs/m2_square.yaml`、`configs/m2_smoke.yaml`、`configs/m2_concurrency.yaml`、`configs/m2_concurrency_overlap.yaml`
- `rmpi_square/{__init__,config,crn,envs,data,critics,rollout,eval,train}.py`
- `rmpi_square/methods/{__init__,base,common,frozen,fullchain_pg,rmpi_family,es_lowdim,registry}.py`
- `tests/test_m2_core.py`、`tests/test_m2_env.py`
- `env/ema_export.sha256`
- `checkpoints/fpo/trc7rbt0_step_110000_ema/{model.safetensors,config.json}`（该目录被 `.gitignore` 忽略）
- `runs/M2/**`（日志、冒烟、计时、回归；该目录被 `.gitignore` 忽略）
- 本文件 `tasks/M2_delivery_r1.md`

未改动：`Docs/**`、`.gitignore`、`env/` 下除 `ema_export.sha256` 外的文件、`tasks/` 下其他文件、`runs/M1/**`、`third_party/**`、`checkpoints/fpo/downloaded_checkpoints/**`。

## 2. 运行过的命令与输出摘要

下列命令均在仓库根目录执行，并带有上文环境变量，除非另行注明。

1. 导出 EMA

```bash
~/anaconda3/envs/RMPI/bin/python -B scripts/m2_export_ema.py
```

输出：35 个张量写入 `checkpoints/fpo/trc7rbt0_step_110000_ema/model.safetensors`，sha256 为 `a91de915195f9e75fc22ffb024b3ba38c306ae56ebeb7d134e0eca767da26eac`。

2. 参考实现自检（工作目录 `Docs/response_matched_policy_improvement`，`PYTHONPATH=$PWD`，`OMP_NUM_THREADS=1`）

```bash
~/anaconda3/envs/RMPI/bin/python -B -m unittest discover -s checks -p 'test_*.py'
```

输出：`Ran 32 tests in 2.831s`，`OK`，退出码 0。日志：`runs/M2/logs/ref_checks.log`。

3. M2 单元测试

```bash
~/anaconda3/envs/RMPI/bin/python -B -m unittest discover -s tests -p 'test_m2_*.py' -v
```

最终一次：`Ran 15 tests in 202.974s`，`OK`，退出码 0。日志：`runs/M2/logs/test_m2.log`。

4. M1 回归

```bash
~/anaconda3/envs/RMPI/bin/python -B tests/test_m1_adapter.py
```

输出：`Ran 6 tests in 268.903s`，`OK`，退出码 0。结果写到 `runs/M2/regression/consistency.json`。`runs/M1/` 未改。日志：`runs/M2/logs/test_m1_adapter.log`。

5. 冒烟

```bash
bash scripts/m2_smoke.sh
```

六个方法退出码都是 0。日志：`runs/M2/logs/smoke_all.log` 与 `runs/M2/logs/smoke_<method>.log`。输出目录：`runs/M2/smoke/<method>/`。

6. 顺序计时（种子 100，正式配置，暖启动 3 轮 + 训练 3 轮，开头和结尾各做一次 200 场景评估）

```bash
# 由 scripts/m2_timing_pilot.sh 的顺序段执行，等价于：
~/anaconda3/envs/RMPI/bin/python -B -m rmpi_square.train --config configs/m2_square.yaml --method rmpi --seed 100 --out runs/M2/timing/rmpi --max-rounds 3 --eval-end-only
~/anaconda3/envs/RMPI/bin/python -B -m rmpi_square.train --config configs/m2_square.yaml --method es_lowdim --seed 100 --out runs/M2/timing/es_lowdim --max-rounds 3 --eval-end-only
~/anaconda3/envs/RMPI/bin/python -B -m rmpi_square.train --config configs/m2_square.yaml --method fullchain_pg --seed 100 --out runs/M2/timing/fullchain_pg --max-rounds 3 --eval-end-only
```

墙钟：rmpi 291 s，es_lowdim 306 s，fullchain_pg 272 s。起点评估均为 94/200。

7. 并发测量

```bash
bash scripts/m2_concurrency.sh
```

solo、2 作业、4 作业完成。6 作业同时启动失败。随后补测了错开启动的 6 作业，见第 6 节。

未启动 100 万步正式训练。

## 3. 验收 B1–B7

| 编号 | 结果 |
|---|---|
| B1 | 通过。EMA 已导出，sha256 已写入 `env/ema_export.sha256`。`test_ema_matches_pickle_and_hash` 与 M1 pickle 加载的 35 个张量逐元素差为 0.0，文件哈希一致。 |
| B2 | 通过。`tests/test_m2_*.py` 共 15 项，退出码 0。 |
| B3 | 通过。参考实现 32 项与 M1 回归 6 项退出码都是 0。 |
| B4 | 通过。六个方法冒烟退出码都是 0，`metrics.jsonl` 与 `eval.jsonl` 含派发 3.9 所列字段。 |
| B5 | 通过。顺序计时完成；2/4 作业并发完成；6 作业因 EGL/显存无法同时运行。M4 估算与并发方案见第 6 节。 |
| B6 | 通过。`Docs/response_matched_policy_improvement` 无改动。方向构造走 `policy_update.prepare_block`（内部调用 `rmpi.writer_basis` 与 `matched.match_covariance`）；方法 4/5/7 的更新走 `Block.finish`；方法 2 走 `calibrated.calibrate`；回报与权重走 `policy_update.returns_and_weights`。 |
| B7 | 偏离见第 7 节。 |

## 4. 实现细节

**EMA。** `scripts/m2_export_ema.py` 用 M1 路径 `source="pickle"` 读入 EMA，把完整 `state_dict`（含归一化统计量）存为 safetensors，并复制 `config.json`。此后 M2 默认 `source="ema_safetensors"`，不再读 pickle。`source=None` 时若导出文件存在就走 safetensors，否则回退到 M1 pickle 路径。

**播种。** 不修改第三方源码。复用环境时原地写回 `env.rng.bit_generator.state`，并检查 `placement_initializer` 及其 sampler 仍引用同一个 `env.rng`。`NutAssemblySquare` 在 `robosuite.make` 之后会消耗 13 次 PCG64 `random()`，因此恢复的是这 13 次之后、第一次场景 reset 之前的状态。新建环境则把 `seed` 传给 `robosuite.make`；wrapper 构造时已经 reset 一次，首帧取 `current_obs()`，不再二次 reset。

**同步轮次。** `SyncVectorSquare` 用 spawn 进程，每个 worker 一个环境，没有 `SAME_STEP` 自动重置。每一波开始时 30 个环境一起按场景种子 reset；先结束的环境空闲等待，本波不再开新回合。因此 done 步返回的就是该回合真实末态观测，不需要从 autoreset info 里抢救旧观测。评估 200 个场景时，最后一波不足 30 个的空位使用 `20_000_000` 起的 dummy 种子，结果丢弃，不进入 200 场景列表。

**特征与内存。** 回放保存 uint8 图像和原始状态；编码后的条件特征在写入回放后缓存，评论家和 V 直接读缓存。计时试跑约 59k 步、3710 个决策时，原始观测约 162 MB，特征缓存约 308 MB。按 100 万步线性外推，单作业回放大约 2.7 GB 原始数据加 5.2 GB 特征，主机内存可承受。

**评论家与 V。** Q 输入为条件特征加 112 维归一化请求动作，MLP 3×512 + LayerNorm，两个评论家独立初始化、独立有放回抽样，目标网络 τ=0.005。V 额外输入 `T_t/400`。第 b 轮开始时只用此前数据训练，训完后本轮冻结。方法 2 只训练 V；方法 4–7 训练 Q1、Q2 和 V。TD 目标在成功时不 bootstrap，超时 bootstrap；`u'` 为本轮开始时策略的干净动作。

**方法。** 方法 4 在 `prepare_block` 之后把 law 换成 `Law(I, I, 1)`，再构造 `Block` 并 `finish`。方法 5 使用 `C = f I + (1-f) h Π_const` 的平方根与逆，再按旧批次响应重算 `trace_ratio`。方法 7 直接使用 `prepare_block` 返回的匹配协方差。方法 2 用 `Y_t = w_t A_t eps_t / (σ n_episodes)` 做全链 VJP，再 `calibrate(..., inverse_root=None, replay_gram=None)`。方法 6 用 `U = P L^{-T}`，`σ_ES` 使旧批次线性化动作 RMS 等于 σ；回合内固定 `z`，执行干净动作；步长按参数扰动 KL 不超过 κ；再按参数 RMS 与动作 RMS 上限回溯，不做 `actual ≥ 0.5 pred` 检查。所有通道加同样噪声，夹爪只记诊断。

**公共随机数。** 场景种子、`eps_bank[25,16,7]`、`z_bank[2]` 都由 `(训练种子, 轮次, 环境序号)` 的 `SeedSequence` 导出，与方法、回合长度无关。请求动作按 `u = base + σ law.inject(eps)` 计算，不调用 `Block.request` 内部随机数。中途成功的块保留完整 16 步 `base` 与 `eps`。

**评估。** 固定种子 `10_000_000 + k`。干净策略，ξ=0，无外加噪声。训练在步数 0、每跨过 50,000 步、以及结束时评估。冻结方法对 θ0 评估两次。主指标为实际步数位置上的梯形面积除以预算。

## 5. 冒烟更新统计

配置：4 环境，n=4，暖启动 1 轮，训练 2 轮，评论家与 V 各 20 步，8 个评估场景。种子 0。六个方法起点评估都是 4/8，成败与长度完全相同。

| 方法 | 轮次 | reason | scale | kl | action_rms | calls | 结束评估 |
|---|---|---|---|---|---|---|---|
| frozen | 0 | frozen | 0 | 0 | 0 | 0 | 4/8，两次相同 |
| fullchain_pg | 1 | accepted | 1.0 | 0.0978 | 0.00299 | 1 | |
| fullchain_pg | 2 | accepted | 1.0 | 0.0890 | 0.00287 | 1 | 3/8 |
| rmpi_iso | 1 | accepted | 1.0 | 0.0228 | 0.00143 | 1 | |
| rmpi_iso | 2 | accepted | 1.0 | 0.0548 | 0.00234 | 1 | 4/8 |
| rmpi_shared | 1 | accepted | 1.0 | 0.0539 | 0.00187 | 1 | |
| rmpi_shared | 2 | accepted | 1.0 | 0.0117 | 0.00059 | 1 | 4/8 |
| es_lowdim | 1 | accepted | 0.0745 | 0.00051 | 0.00162 | 2 | |
| es_lowdim | 2 | accepted | 0.504 | 0.00250 | 0.00324 | 1 | 4/8 |
| rmpi | 1 | accepted | 0.247 | 0.00373 | 0.00162 | 2 | |
| rmpi | 2 | accepted | 1.0 | 0.0216 | 0.00288 | 1 | 4/8 |

小样本下更新被接受。这些成功率只说明流程跑通，不作为方法比较。

计时试跑（种子 100，约 5.9 万步）最终评估：rmpi 90/200，es_lowdim 95/200，fullchain_pg 91/200。起点 94/200。这是短程试跑，不是正式结果。

## 6. M4 耗时估算与并发方案

### 6.1 实测

顺序计时，GPU1，30 环境，种子 100：

| 方法 | 暖启动一轮 | 首次训练轮 | 其后训练轮 | 200 场景评估 |
|---|---|---|---|---|
| rmpi | 11.47 s | 29.72 s | 18.67 s | 首次 95.3 s，其后 81.6 s |
| es_lowdim | 11.84 s | 33.61 s | 23.78 s | 首次 94.4 s，其后 82.3 s |
| fullchain_pg | 11.97 s | 16.16 s | 14.81 s | 首次 96.5 s，其后 81.6 s |

每轮约 9794 环境步。同步轮次下，训练轮仿真约 12 s，明显高于 M1 失步后约 270–296 env-steps/s 的吞吐。

并发（每作业 30 环境，配置 `configs/m2_concurrency.yaml`，评论家步数减为 200，不做评估；用训练轮总时间相对 solo 的比值）：

| 同时作业数 | 放置 | 训练轮总时间 | 相对 solo |
|---|---|---|---|
| 1 | GPU1 | 16.46 s | 1.00 |
| 2 | 每卡 1 个 | 18.88 s | 1.15 |
| 4 | 每卡 2 个 | 22.89 s | 1.39 |
| 6 | 每卡 3 个 | 未能同时运行 | — |

6 作业同时启动时，两张卡显存升到约 23.8 GB / 22.9 GB，出现 `CUDA out of memory` 和 `Offscreen framebuffer is not complete`。错开启动后，每卡第 3 个作业仍在创建环境或第一次编码时 OOM；其中一个作业在 CUDA 初始化失败后落到 CPU。因此 6×30 环境不可用。

测量时 GPU0 只有显示进程，约占 0.9 GB。派发时写明 GPU0 上有其他进程；若 M4 启动时 GPU0 仍被占用，应改为每卡更少作业，或全部放到空闲卡上。

### 6.2 公式

单方法、单种子、GPU1 独占：

```
N_round = min { n : n * 9794 >= 1_000_000 } = 103
N_warm = 3
N_train = 100
N_eval = 22
  # 步数 0 一次，跨过 50k,100k,...,1000k 各一次，结束再一次；
  # 100 万步边界与结束评估会落在同一位置，这里按实现计两次。

T_job(m) = N_warm * T_warm(m)
         + T_first(m)
         + (N_train - 1) * T_later(m)
         + T_eval_first
         + (N_eval - 1) * T_eval_later
```

代入上表：

- `T_job(rmpi) = T_job(rmpi_iso) = T_job(rmpi_shared) = 3721 s = 62.0 min`
- `T_job(es_lowdim) = 4233 s = 70.5 min`
- `T_job(fullchain_pg) = 3327 s = 55.5 min`
- `T_job(frozen) = 2 * 90 s = 180 s`

方法 4、5 与方法 7 共用评论家、方向构造和 `Block.finish`，计时按方法 7。

SFG 尚未实现。它与其他方法共享采集、评论家和评估，更新是穿过 K=10 的全链 Q 梯度，并带函数空间限制。采集接近各向同性探索，更新重于方法 2 的得分 VJP，也重于方法 7 约 1.6 s 的 `Block.finish`。因此取

```
T_job(sfg) = 1.25 * T_job(rmpi) = 4652 s = 77.5 min
```

系数 1.25 覆盖更重的全链反传，并留一点未实测余量。

18 个主作业加 3 个 SFG：

```
T_jobs = 3 * (T_frozen + T_pg + 3 * T_rmpi + T_es) + 3 * T_sfg
       = 70666 s
       = 19.63 作业小时
```

推荐并发 **4**：两张卡各 2 个作业，每作业 30 环境。慢化系数 `s_4 = 1.391`。

```
T_wall(c, s) = T_jobs * s / c
T_wall(4, 1.391) = 6.82 小时
T_wall(2, 1.148) = 11.26 小时
T_wall(1, 1.000) = 19.63 小时   # 仅 GPU1
```

6 并发不列入方案。启动 6 个作业前需要确认两张卡都能再放下约 2×30 个 EGL 环境；第 3 个 30 环境作业会把单卡推到 24 GB 上限附近。

## 7. 未完成、存疑与偏离

1. **6 作业并发未测到稳态速度。** 派发要求测量 2、4、6。6 在 30 环境设定下因显存失败。已记录失败日志：`runs/M2/logs/conc_6_*.log`、`conc_6_retry_*.log`、`conc_6_overlap_*.log`。
2. **并发配置不是正式训练量。** `configs/m2_concurrency.yaml` 把评论家/V 步数改为 200，并 `--no-eval`，只为在约 2 轮内比较采集速度。正式 M4 仍用 `configs/m2_square.yaml`。
3. **计时试跑加了 `--max-rounds 3 --eval-end-only`。** 这是为了按派发 4.3 只跑暖启动 3 轮、训练 3 轮和首尾评估。正式配置本身仍按每 5 万步评估。
4. **同步轮次绕开了 `SAME_STEP` 自动重置。** 末态观测就是该回合最后一次 `step` 的返回值。
5. **评估余波使用 dummy 种子。** 只为填满 30 个并行环境，结果丢弃。
6. **`load_square_policy` 的默认 source。** 导出文件存在时，未显式传 `source` 的调用会读 safetensors。M1 回归因此走了 EMA 导出文件；张量与 pickle EMA 一致。
7. **`halvings`。** 方法 4/5/7 的回溯次数来自参考实现 `calibrate` 的默认值 3，与配置默认值相同。方法 6 读取配置中的 `halvings`。`Block.finish` 未增加新参数，以免改参考实现。
8. **M1 移交 N1 的逐通道裁剪率。** 按派发 3.9 记录 OSC 越界率（通道 0–5 任一绝对值大于 1）、夹爪符号翻转率和得分能量，没有另写 7 路裁剪率向量。
9. **评论家下一步动作每轮对全部旧数据重算。** 回放增大后，这部分会随数据量上升。当前 5.9 万步时，其后训练轮的评论家训练约 4.3–5.2 s。100 万步时若明显变慢，M4 墙钟会高于第 6 节外推。
10. **未实现 SFG，未选超参数，未跑正式实验。** 这些属于 M3/M4。
11. **`scripts/m2_timing_pilot.sh` 在顺序计时后仍写了并发段。** 实际并发是后来用 `scripts/m2_concurrency.sh` 跑完的，因为第一次并发启动时脚本尚未落盘。

没有放宽测试阈值，没有修改参考实现，没有按任务屏蔽夹爪通道。
