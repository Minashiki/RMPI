# M3 交付 r4

日期：2026-12-21。仓库：`/home/minashiki/RMPI`。未执行 `git commit`。未启动任何 100 万步训练。未启动真实开发队列。未启动 F4 正式实测。未安装、升级或卸载任何包。本次只改 `scripts/m3_run_queue.py`、`scripts/m3_concurrency.py`、`tests/test_m3_queue.py`、`tests/test_m3_concurrency.py`，并新建本文件。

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
- `scripts/m3_run_queue.py`：收到 SIGINT、SIGTERM、SIGHUP 时停止本工作进程启动的训练进程组（先 SIGTERM，最多等 30 秒，再 SIGKILL），确认退出后才释放锁，以非零退出码结束，不再领取新作业。等待资源或 SFG 名额时收到信号也会退出。清理期间忽略后续同类信号。中断不写 `failure.json`，汇总日志记 `interrupted=True`，下次启动重跑该作业。`FileLock.release()` 只关闭本进程的文件描述符，不调用 `LOCK_UN`。工作进程被 `kill -9` 时，子进程仍继续跑并占着锁。
- `scripts/m3_concurrency.py`：协议号改为 `r4`。`rmpi` 减速比两边都排除第一个训练轮，排除原因写入报告。第一段仍跑 6 轮，用后 5 轮。收到 SIGINT、SIGTERM、SIGHUP 时停止本脚本启动的作业后退出，该段 `status` 记为 `interrupted`，不得当作完成。
- `tests/test_m3_queue.py`：三种信号各测一次，检查子进程和孙进程已退出、没有 `failure.json`、另一个工作进程能重跑该作业、同一作业不会同时跑两份；等待资源时收到信号能退出；保留原有 `kill -9` 测试。
- `tests/test_m3_concurrency.py`：检查第一个训练轮被排除；收到信号后本脚本启动的作业已退出，且该段未标为完成。

### 新建
- `tasks/M3_delivery_r4.md`

## 2. 测试命令与结果

| 命令 | 日志 | 结果 |
|---|---|---|
| `$PY -B tests/test_m3_queue.py` | `runs/M3/logs/test_m3_queue_r4.log` | Ran 15, OK, 32.726s |
| `$PY -B tests/test_m3_concurrency.py` | `runs/M3/logs/test_m3_concurrency_r4.log` | Ran 7, OK, 36.472s |
| `$PY -B tests/test_m3_select.py` | `runs/M3/logs/test_m3_select_r4.log` | Ran 10, OK, 0.271s |
| `$PY -B scripts/m3_concurrency.py --quick` | `runs/M3/logs/m3_concurrency_quick_r4.log`，`runs/M3/timing/concurrency_quick/` | 退出码 0，281.8 s |

按 r4 验收只重跑了上述三个测试文件和 `--quick`。其他 `tests/test_m3_*.py` 未重跑。

## 3. `--quick` 报告摘要

输出：`runs/M3/timing/concurrency_quick/report.md`。协议号 `r4`。三段都成功。当时 GPU1 无他人计算进程。本脚本作业 PSS 峰值约 6.2–7.1 GB。整卡显存峰值 2211 / 5458 / 6534 MiB，都低于 20 GB。

第一段 `rmpi` 跑满 6 个训练轮。计入第 2–6 轮，平均墙钟 9.20 s。第 1 轮排除，原因是 `first train round excluded: extra critic warmup`。

第二段：
- `rmpi` 计入第 2–5 轮，第 1 轮因额外 critic 预热排除。平均墙钟 9.75 s，相对第一段减速比 1.060。这是 4 环境 `--quick` 数字，不能代替正式结论。
- SFG 第 1 轮计入，第 2 轮因为没有整轮落在 `rmpi` 的 critic 更新或训练轮期间而排除。
- SFG 结束后脚本向本段 `rmpi` 进程树发 SIGTERM，`exit=-15`，`stopped_by_script=true`，不算失败。

第三段两个 SFG 同卡跑完。`sfg_3e-6` 两轮都计入；`sfg_3e-5` 第 2 轮因未整段落在对方更新期间而排除。SFG 减速比相对 `runs/M3/timing/sfg/timing.json`。r1 是没有他人负载时测的。`--quick` 把 U 降到 0.02、critic 步数也缩小，因此 quick 的每步减速比只说明脚本走通。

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

作业按 M2 单作业耗时从长到短领取：`es_lowdim` 5105 s，`rmpi` / `rmpi_iso` / `rmpi_shared` 4274 s，`fullchain_pg` 3475 s。每个作业启动前要求主机可用内存至少 60 GB、本卡空闲显存至少 11 GiB；不足则等待，每 60 秒重查，每 10 分钟写一行日志。停掉 tmux 会话时，工作进程会先停掉自己的训练再退出。

## 5. F4 命令与预计时长

正式实测没有启动。用户启动命令：

```bash
tmux new-session -d -s m3_f4_concurrency "mkdir -p /home/minashiki/RMPI/runs/M3/logs && cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_concurrency.py > /home/minashiki/RMPI/runs/M3/logs/m3_concurrency.log 2>&1"
```

正式脚本使用 `configs/m3_square.yaml`：30 环境、每轮 30 回合、完整暖启动 critic、种子 100、关闭评估。第一段启动前要求主机可用内存至少 60 GB、GPU1 空闲显存至少 11.5 GiB；后两段至少 110 GB 和 22 GiB。不足则跳过该段并在最后以非零退出。协议号是 `r4`，旧的 `--quick` 完成标记不会被正式目录误用；正式目录若已有旧协议结果，也会重跑。

预计时长：第一段 `rmpi` 6 个训练轮，约 10–15 分钟；第二段受 SFG 完整暖启动 critic（r1 外推约 590 s）和两轮训练限制，约 25–40 分钟；第三段两个 SFG 同卡，约 35–50 分钟。合计大约 1.5–2 小时。若 GPU 上仍有其他负载，实际时间会更长。输出目录是 `runs/M3/timing/concurrency/`。

第二段 `rmpi` 的 `--max-rounds` 设为 80，保证它能覆盖 SFG 的 critic 更新和两轮训练，同时远低于 100 万步预算。SFG 结束后由脚本停止该 `rmpi` 进程树。`rmpi` 减速比两边都排除第一个训练轮。

## 6. 存疑之处

1. `--quick` 仍用 4 环境、1 轮暖启动、缩小的 critic 步数和 U=0.02，种子 0。正式三段用种子 100。quick 的空闲显存门槛降为第一段 4 GiB、后两段 8 GiB，因为 4 环境作业占用远小于正式 30 环境作业。
2. 轮次起止时间来自每秒轮询，误差大约 1 秒。边界上的轮次可能被排除。这次 `--quick` 第二段 `rmpi` 第 5 轮整段落在对方更新期间，因此计入；上一轮 quick 曾排除第 5 轮。
3. 第二段 `rmpi` 在 SFG 结束后被停止，没有 `summary.json`。这是预期行为。
4. 队列测试在 `kill -9`、重复启动和信号中断用例里仍有未关闭管道的 `ResourceWarning`，断言和退出码都通过。
5. `MAX_SFG_PER_GPU = 1`，F4 正式结果出来后可以改这个常量。
6. 工作进程被 `kill -9` 时仍不停止训练子进程，子进程继续占着作业锁。这是按派发保留的行为。
7. 未写入 `configs/m4_square.yaml`，未启动开发种子训练，未执行 git commit。工作区里 `Docs/PLAN.md` 等既有未提交改动本次没有动。
