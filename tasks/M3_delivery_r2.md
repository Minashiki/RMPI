# M3 交付 r2

日期：2026-12-21。仓库：`/home/minashiki/RMPI`。未执行 `git commit`。未启动任何 100 万步训练。未启动 F5 真实队列。未启动 F4 正式实测。未安装、升级或卸载任何包。

运行环境：conda `RMPI`（`~/anaconda3/envs/RMPI/bin/python`）。计算命令使用 GPU1。第 6 节优先：F4 正式实测改由用户在 tmux 中运行。

公共环境变量：

```bash
REPO=/home/minashiki/RMPI
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
PY=$HOME/anaconda3/envs/RMPI/bin/python
```

## 1. 文件清单

### 修改
- `rmpi_square/sfg.py`：去掉全局精度开关；增加非有限值检查；`d(1e-12)>δ` 或 α=0 时返回 θ 副本
- `rmpi_square/sfg_critics.py`：critic 损失在反传前检查有限
- `rmpi_square/methods/sfg.py`：断言 matmul TF32 关闭；记录 `action_rms` / `probe_action_rms`；`kl`/`first_derivative`/`snr_proxy` 为 `None`；提交时检查提案、距离和已提交参数
- `rmpi_square/train.py`：按文件名清理旧结果；创建方法前设置 `cpu_threads`；捕获非有限值和其他异常并写 `failure.json`；打印实际线程数
- `rmpi_square/config.py`：默认 `cpu_threads=4`
- `rmpi_square/crn.py`：训练场景种子同时避开 FILL 与 DEV 区间
- `rmpi_square/eval.py`、`methods/common.py`、`methods/es_lowdim.py`、`methods/fullchain_pg.py`、`methods/rmpi_family.py`、`methods/registry.py`：承接 r1 的瞄准系数与方法注册，本次保持这些接口
- `configs/m3_square.yaml`、`configs/m3_smoke.yaml`、`configs/m3_dev.yaml`、`configs/m3_dev/*`：写入 `cpu_threads: 4`
- `scripts/m3_sfg_timing.py`：线程数改从配置读取
- `scripts/m3_dev_commands.sh`：只打印队列 tmux 命令
- `scripts/m3_select.py`：补全输入检查、发散淘汰和 1 个百分点容差
- `tests/test_m3_aim.py`、`tests/test_m3_evalset.py`、`tests/test_m3_sfg.py`：补 F2/F3/F8/F9 测试
- `tests/test_m1_adapter.py`：回归输出路径仍指向 `runs/M3/regression/consistency.json`

`Docs/response_matched_policy_improvement/calibrated.py` 相对 `e6e6e4b` 的 diff 与 r1 相同，本次未再改。`Docs/PLAN.md` 仍是他人留下的未提交改动，本次未改。

### 新建
- `scripts/m3_check_start.py`：逐位比较第 0 步评估和第一轮暖启动统计
- `scripts/m3_run_queue.py`：按阶段/σ/GPU/队列顺序跑作业，带锁、跳过、失败后续跑和替身命令
- `scripts/m3_concurrency.py`：F4 三段同卡测量；`--quick` 走小配置；正式实测由用户启动
- `tests/test_m3_select.py`、`tests/test_m3_queue.py`、`tests/test_m3_failure.py`
- `tasks/M3_delivery_r2.md`

## 2. 命令与输出摘要

| 命令 | 日志 / 产物 | 结果 |
|---|---|---|
| 参考自检 32 项 | `runs/M3/logs/ref_checks.log` | Ran 32, OK, 2.478s |
| `$PY -B tests/test_m3_evalset.py` | `runs/M3/logs/test_m3_evalset_r2.log` | Ran 4, OK |
| `$PY -B tests/test_m3_select.py` | `runs/M3/logs/test_m3_select_r2.log` | Ran 7, OK |
| `$PY -B tests/test_m3_queue.py` | `runs/M3/logs/test_m3_queue_r2.log` | Ran 4, OK |
| `$PY -B tests/test_m3_aim.py` | `runs/M3/logs/test_m3_aim_r2.log` | Ran 4, OK |
| `$PY -B tests/test_m3_sfg.py` | `runs/M3/logs/test_m3_sfg_r2.log` | Ran 14, OK, 9.105s |
| `$PY -B tests/test_m3_failure.py` | `runs/M3/logs/test_m3_failure_r2.log` | Ran 2, OK, 25.044s |
| `$PY -B -m unittest discover -s tests -p 'test_m2_*.py' -v` | `runs/M3/logs/test_m2_r2.log` | Ran 19, OK, 251.486s |
| `$PY -B tests/test_m1_adapter.py` | `runs/M3/logs/test_m1_adapter_r2.log` | Ran 6, OK, 279.504s；与 `runs/M1/consistency.json` 的 `diff` 为空 |
| `bash scripts/m3_smoke.sh` | `runs/M3/logs/smoke_all_r2.log` | 7 方法退出码 0 |
| `$PY -B scripts/m3_check_start.py` 七个冒烟目录 | `runs/M3/logs/check_start_r2.log` | 通过 |
| SFG 正式 200 场景第 0 步 | `runs/M3/logs/sfg_eval0_r2.log`，`runs/M3/timing/sfg_eval0/` | 94/200，与 M2 第 0 步逐位相同，退出码 0 |
| `$PY -B scripts/m3_concurrency.py --quick` | `runs/M3/logs/m3_concurrency_quick.log`，`runs/M3/timing/concurrency_quick/` | 退出码 0，224.7 s |
| 同上再跑一次，确认已完成段跳过 | `runs/M3/logs/m3_concurrency_quick_skip.log` | 退出码 0，0.06 s |
| `bash scripts/m3_dev_commands.sh 1` | 终端打印 | 只打印 4 条命令，未启动 |

## 3. D1–D11

**D1.** `git diff e6e6e4b -- Docs/response_matched_policy_improvement/calibrated.py` 仍只有新增 `action_rms_aim` 和初始步长那一行。参考自检 32 项通过。

**D2.** 七方法冒烟退出码都是 0。`m3_check_start.py` 对七个目录通过。各冒烟日志均有 `cpu_threads=4 torch_num_threads=4`。

**D3.** SFG 正式评估集第 0 步 `success=94/200`，耗时 98.5 s。`lengths` 与 `success_flags` 和 `runs/M2/timing/rmpi/eval.jsonl` 第 0 步逐位相同。为把单项控制在 10 分钟内，这次运行用正式 200 场景、1 轮暖启动、0 个训练轮；第 0 步发生在暖启动之前。

**D4.** `test_action_rms_matches_hand_calculation` 与手算一致。冒烟 SFG 两轮 `action_rms` 为 0.002904 与 0.004055，都不是 0；`probe_action_rms` 为 0.002882 与 0.003669；`kl`、`first_derivative`、`snr_proxy` 为 `None`。

**D5.** 单元测试覆盖 critic 损失、actor 损失、提案参数 NaN/Inf，以及 α=0 返回 θ 副本。`train.py` 在 `FloatingPointError` 时写 `failure.json`（`reason="non_finite"`）并以退出码 1 结束，不写 `summary.json`。

**D6.** 见第 4 节。正式实测未跑。

**D7.** `tests/test_m3_queue.py` 用替身命令覆盖依次执行、失败后继续、已完成跳过、未完成重跑、重复启动被拒、异常退出后续跑。测试过程有 `ResourceWarning: unclosed file`，退出码仍是 0。

**D8.** `tests/test_m3_select.py` 覆盖每种不符、NaN 得分、发散淘汰、默认值被淘汰、三个都淘汰、恰好 1 个百分点、记录不互相覆盖。

**D9.** 清理测试确认只删除该目录下指定文件名。七个冒烟日志都打印 `torch_num_threads=4`。`rmpi` 单作业训练轮是否不慢于 M2，改由用户跑完 F4 第一段后判定，本次不判。

**D10.** `tests/test_m3_evalset.py` 用修改前快照核对种子 0–4 与 100、前 200 轮、每轮 30 个环境的场景序列，全部相同。这些序列里没有落入正式评估、FILL、DEV 区间的种子。

**D11.** `tests/test_m3_*.py`、`tests/test_m2_*.py`、M1 回归全部退出码 0。`runs/M3/regression/consistency.json` 与 `runs/M1/consistency.json` 相同。

## 4. F4：脚本、`--quick`、tmux 与预计时长

正式实测没有启动。交付脚本 `scripts/m3_concurrency.py`：只使用 GPU1；环境变量与 F5 相同；三段依次为单独 `rmpi`、SFG 3e-6 + `rmpi`、SFG 3e-6 + SFG 3e-5；已完成段重跑时跳过；某段失败记录退出码并继续；启动前检查空闲显存，第一段至少 11.5 GiB，后两段至少 22 GiB，不足则跳过并在最后以非零退出；每 5 秒记录整卡显存、利用率、GPU1 计算进程 PID 与显存（标明是否本脚本启动）以及主机内存；某段出现其他计算进程时，报告把该段耗时和减速比标为“有他人负载”。

重叠判定：两个作业的重叠区间是 `[max(开始), min(结束)]`。采样点时间落在该区间内才计入重叠。`rmpi` 减速比 = 该次训练轮平均耗时 / 第一段单独 `rmpi` 的训练轮平均耗时。F4 没有单独 SFG 段，因此 SFG 减速比记为空。

`--quick` 使用 4 个环境、1 轮暖启动、2 个训练轮、U=0.02、关闭评估，输出在 `runs/M3/timing/concurrency_quick/`。三段都成功，总时间 224.7 s。当时 GPU1 上有其他计算负载，三段都标为“有他人负载”。本脚本自己的计算进程显存峰值：第一段 1046 MiB，第二段 3166 MiB，第三段 4246 MiB，都低于 20 GB。整卡峰值 3300 / 6545 / 7623 MiB。这些数字只说明脚本走通，不能代替正式并发结论。

用户启动正式实测的 tmux 命令：

```bash
tmux new-session -d -s m3_f4_concurrency "mkdir -p /home/minashiki/RMPI/runs/M3/logs && cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_concurrency.py > /home/minashiki/RMPI/runs/M3/logs/m3_concurrency.log 2>&1"
```

正式实测预计时长：第一段单独 `rmpi` 约 6–8 分钟；第二段受 SFG 完整暖启动 critic（r1 外推约 590 s）和两轮训练限制，约 30–40 分钟；第三段两个 SFG 同卡，约 35–50 分钟。合计大约 1.5–2 小时。当前 GPU 上若仍有其他负载，实际时间会更长。输出目录是 `runs/M3/timing/concurrency/`。

并发方案与总耗时先沿用 r1，等正式实测后再改：

- SFG 单作业沿用 10.21 h
- 非 SFG 沿用 M2：fullchain_pg 3475 s，rmpi / rmpi_iso / rmpi_shared 各 4274 s，es_lowdim 5105 s，frozen 191 s
- 第一阶段 15 个运行顺序合计 64206 s = 17.84 h；按 4 并发、慢化 1.391，墙钟约 6.20 h
- 第二阶段 3 个 SFG 顺序 30.64 h；每卡 1 个 SFG、两卡并行时墙钟 20.43 h
- 开发两阶段墙钟合计约 26.63 h
- M4 的 19 个运行顺序合计 48.53 h；保守墙钟约 26.65 h
- 非 SFG 每卡最多 2 个作业。SFG 在正式同卡实测完成前，仍按每卡 1 个

因此第二阶段队列仍是保守安排：GPU0 队列 0 跑 3e-7，GPU0 队列 1 为空，GPU1 队列 0 跑 3e-6，GPU1 队列 1 跑 3e-5。

## 5. 开发队列命令

第一阶段，只打印、未启动：

```bash
tmux new-session -d -s m3p1_gpu0_q0 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 1 --gpu 0 --queue 0"
tmux new-session -d -s m3p1_gpu0_q1 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 1 --gpu 0 --queue 1"
tmux new-session -d -s m3p1_gpu1_q0 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 1 --gpu 1 --queue 0"
tmux new-session -d -s m3p1_gpu1_q1 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 1 --gpu 1 --queue 1"
```

第二阶段示例（σ=0.07，正式 F4 完成前的保守安排）：

```bash
tmux new-session -d -s m3p2_s0070_gpu0_q0 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 2 --sigma 0.07 --gpu 0 --queue 0"
tmux new-session -d -s m3p2_s0070_gpu1_q0 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 2 --sigma 0.07 --gpu 1 --queue 0"
tmux new-session -d -s m3p2_s0070_gpu1_q1 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 2 --sigma 0.07 --gpu 1 --queue 1"
```

若第二阶段配置缺失，`m3_dev_commands.sh` 会打印生成命令：`$PY -B scripts/m3_make_dev_configs.py --phase 2 --sigma <sigma>`。当前 σ=0.07 的三个学习率配置已经存在。

## 6. 偏离、未完成与存疑

1. 按第 6 节，没有启动 F4 正式实测，也没有据此改并发方案和总耗时。
2. D9 的“`rmpi` 单作业训练轮耗时不慢于 M2”留给正式 F4 第一段，本次只给出线程数证据。
3. D3 为避免单项超过 10 分钟，使用 1 轮暖启动和 0 个训练轮。第 0 步在暖启动之前，94/200 与逐位比较不受影响。第一次曾把暖启动设为 0，第 0 步已经写出 94/200，随后因空回放无法建探针集而以非零退出；已用 1 轮暖启动重跑并得到退出码 0。
4. `--quick` 为满足 5 分钟上限，关闭了评估，并把 SFG 的 U 设为 0.02。正式脚本仍用 `configs/m3_square.yaml` 的 30 环境、每轮 30 回合和完整暖启动 critic。
5. F4 没有单独 SFG 基准段，报告里的 SFG 减速比为空。正式结果出来后，若要算 SFG 减速比，需要另测单独 SFG，或改用 r1 的单作业轮耗时作参照。
6. 队列测试有未关闭文件的 `ResourceWarning`，断言和退出码都通过，没有放宽检查。
7. 方法 4/5/7 仍通过 `finish_block` 注入 `action_rms_aim`，不改受保护的 `policy_update.py`。
8. 未写入 `configs/m4_square.yaml`，未启动开发种子或 M4 的 100 万步训练，未启动 F5 队列，未执行 git commit。
9. 工作区 `Docs/PLAN.md` 有他人留下的未提交改动，本次没有改它。
