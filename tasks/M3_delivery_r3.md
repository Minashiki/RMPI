# M3 交付 r3

日期：2026-12-21。仓库：`/home/minashiki/RMPI`。未执行 `git commit`。未启动任何 100 万步训练。未启动真实开发队列。未启动 F4 正式实测。未安装、升级或卸载任何包。`rmpi_square/`、`configs/`、`Docs/`、`scripts/m3_check_start.py` 未改。

运行环境：conda `RMPI`（`~/anaconda3/envs/RMPI/bin/python`）。计算命令使用 GPU1。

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

## 1. 改动清单

### 修改
- `scripts/m3_select.py`：第 0 步评估在全部运行之间比较；第一轮暖启动只在同一 σ 内比较。被 `non_finite` 淘汰的运行也核对 `config.json`。
- `scripts/m3_concurrency.py`：三段都不做评估；第一段 `rmpi` 跑 6 个训练轮；第二段 SFG 跑 2 轮，`rmpi` 一直跑到 SFG 结束后由脚本停掉本作业进程树；用每秒轮询 `metrics.jsonl` 记录到达时间；只统计整轮落在对方 critic 更新或训练轮期间的轮次；按进程树 PSS 记主机内存峰值；每段启动前检查主机可用内存。
- `scripts/m3_run_queue.py`：四个固定队列改为共享作业池。参数改为 `--phase`、`--sigma`、`--gpu`、`--worker`。每个作业一把 `flock` 锁，锁文件描述符传给训练子进程，工作进程被强行结束后子进程仍占着锁。第二阶段同一张卡最多 1 个 SFG，上限常量 `MAX_SFG_PER_GPU = 1`。
- `tests/test_m3_select.py`：不同 σ 使用不同暖启动假数据；补同一 σ 暖启动不符、第 0 步不符、淘汰运行配置不符。
- `tests/test_m3_queue.py`：改为覆盖 3 个工作进程跑完 15 个作业、中途加入第 4 个、失败跳过与 `--retry-failed`、中断重跑、`kill -9` 后不重复启动、同一编号拒绝、内存或显存不足等待、第二阶段每卡最多 1 个。

`scripts/m3_dev_commands.sh` 仍只调用 `--print-tmux`，本次没有改这个文件。打印内容由 `m3_run_queue.py` 更新。

### 新建
- `tests/test_m3_concurrency.py`
- `tasks/M3_delivery_r3.md`

## 2. 测试命令与结果

| 命令 | 日志 | 结果 |
|---|---|---|
| `$PY -B tests/test_m3_select.py` | `runs/M3/logs/test_m3_select_r3.log` | Ran 10, OK |
| `$PY -B tests/test_m3_queue.py` | `runs/M3/logs/test_m3_queue_r3.log` | Ran 11, OK, 24.942s |
| `$PY -B tests/test_m3_concurrency.py` | `runs/M3/logs/test_m3_concurrency_r3.log` | Ran 5, OK |
| `$PY -B tests/test_m3_evalset.py` | `runs/M3/logs/test_m3_evalset_r3.log` | Ran 4, OK |
| `$PY -B tests/test_m3_aim.py` | `runs/M3/logs/test_m3_aim_r3.log` | Ran 4, OK |
| `$PY -B tests/test_m3_sfg.py` | `runs/M3/logs/test_m3_sfg_r3.log` | Ran 14, OK, 8.728s |
| `$PY -B tests/test_m3_failure.py` | `runs/M3/logs/test_m3_failure_r3.log` | Ran 2, OK, 24.080s |
| `$PY -B scripts/m3_concurrency.py --quick` | `runs/M3/logs/m3_concurrency_quick_r3.log`，`runs/M3/timing/concurrency_quick/` | 退出码 0，267.3 s |
| 同上再跑一次，确认已完成段跳过 | `runs/M3/logs/m3_concurrency_quick_r3_skip.log` | 退出码 0，0.005 s |

`tests/test_m3_*.py` 全部退出码 0。未重跑 M1、M2 回归和七方法冒烟。

## 3. `--quick` 报告摘要

输出：`runs/M3/timing/concurrency_quick/report.md`。三段都成功。当时 GPU1 无他人计算进程。本脚本作业 PSS 峰值约 6.2–6.9 GB。整卡显存峰值 2211 / 5456 / 6534 MiB，都低于 20 GB。

重叠判定：`metrics.jsonl` 没有绝对时间，脚本每秒读取新增行并记下到达时间。一轮从上一行到达（或作业启动）开始，到本轮 `train` 行到达结束。只有整轮都落在另一个作业的暖启动 critic 或训练轮期间才计入。暖启动采集不算 critic 更新或训练轮。

第二段：
- SFG 暖启动 critic 区间约为作业启动后的 critic 更新窗口；`rmpi` 第 2、3、4 轮整轮落在该窗口或随后的 SFG 训练轮内，计入减速比。
- `rmpi` 第 1 轮开始早于 SFG critic，第 5 轮结束晚于 SFG 第 2 个训练轮，这两轮排除。
- SFG 结束后脚本向本段 `rmpi` 进程树发 SIGTERM，`exit=-15`，`stopped_by_script=true`，不算失败。
- 计入轮次的 `rmpi` 平均墙钟 10.00 s，相对第一段 9.34 s，减速比 1.071。这是 4 环境 `--quick` 数字，不能代替正式结论。

SFG 减速比相对 `runs/M3/timing/sfg/timing.json`。r1 是没有他人负载时测的。`--quick` 把 U 降到 0.02、critic 步数也缩小，因此 quick 的每步减速比只说明脚本走通。

## 4. 开发队列命令原文

第一阶段：

```bash
# M3 development-seed worker commands. Printed only; nothing is launched.
# Each line starts one worker that claims jobs from the shared pool.
# Phase 1: start 3 workers first (GPU0: 1, GPU1: 2).
tmux new-session -d -s m3p1_gpu0_w0 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 1 --gpu 0 --worker 0"
tmux new-session -d -s m3p1_gpu1_w1 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 1 --gpu 1 --worker 1"
tmux new-session -d -s m3p1_gpu1_w2 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 1 --gpu 1 --worker 2"
# 机器空闲时再开
tmux new-session -d -s m3p1_gpu0_w3 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 1 --gpu 0 --worker 3"
```

第二阶段示例（σ=0.07）：

```bash
# M3 development-seed worker commands. Printed only; nothing is launched.
# Each line starts one worker that claims jobs from the shared pool.
# Phase 2: one worker per GPU. Script enforces at most 1 SFG job per GPU.
tmux new-session -d -s m3p2_s0070_gpu0_w0 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 2 --sigma 0.07 --gpu 0 --worker 0"
tmux new-session -d -s m3p2_s0070_gpu1_w1 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_run_queue.py --phase 2 --sigma 0.07 --gpu 1 --worker 1"
```

作业按 M2 单作业耗时从长到短领取：`es_lowdim` 5105 s，`rmpi` / `rmpi_iso` / `rmpi_shared` 4274 s，`fullchain_pg` 3475 s。每个作业启动前要求主机可用内存至少 60 GB、本卡空闲显存至少 11 GiB；不足则等待，每 60 秒重查，每 10 分钟写一行日志。

## 5. F4 命令与预计时长

正式实测没有启动。用户启动命令：

```bash
tmux new-session -d -s m3_f4_concurrency "mkdir -p /home/minashiki/RMPI/runs/M3/logs && cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_concurrency.py > /home/minashiki/RMPI/runs/M3/logs/m3_concurrency.log 2>&1"
```

正式脚本使用 `configs/m3_square.yaml`：30 环境、每轮 30 回合、完整暖启动 critic、种子 100、关闭评估。第一段启动前要求主机可用内存至少 60 GB、GPU1 空闲显存至少 11.5 GiB；后两段至少 110 GB 和 22 GiB。不足则跳过该段并在最后以非零退出。

预计时长：第一段 `rmpi` 6 个训练轮，约 10–15 分钟；第二段受 SFG 完整暖启动 critic（r1 外推约 590 s）和两轮训练限制，约 25–40 分钟；第三段两个 SFG 同卡，约 35–50 分钟。合计大约 1.5–2 小时。若 GPU 上仍有其他负载，实际时间会更长。输出目录是 `runs/M3/timing/concurrency/`。

第二段 `rmpi` 的 `--max-rounds` 设为 80，保证它能覆盖 SFG 的 critic 更新和两轮训练，同时远低于 100 万步预算。SFG 结束后由脚本停止该 `rmpi` 进程树。

## 6. 存疑之处

1. `--quick` 仍用 4 环境、1 轮暖启动、缩小的 critic 步数和 U=0.02，种子 0。正式三段用种子 100。quick 的空闲显存门槛降为第一段 4 GiB、后两段 8 GiB，因为 4 环境作业占用远小于正式 30 环境作业。
2. 轮次起止时间来自每秒轮询，误差大约 1 秒。边界上的轮次可能被排除。
3. 第二段 `rmpi` 在 SFG 结束后被停止，没有 `summary.json`。这是预期行为。
4. 队列测试在 `kill -9` 和重复启动用例里仍有未关闭管道的 `ResourceWarning`，断言和退出码都通过。
5. `MAX_SFG_PER_GPU = 1`，F4 正式结果出来后可以改这个常量。
6. 未写入 `configs/m4_square.yaml`，未启动开发种子训练，未执行 git commit。工作区里 `Docs/PLAN.md` 等既有未提交改动本次没有动。
