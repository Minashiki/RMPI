# M3 验收 r5（Claude）

日期：2026-12-21。对象：`tasks/M3_delivery_r4.md`。

## 1. 结论：M3 代码验收通过

S5、S6 通过。r3 只改了三个脚本和测试，r4 只改了 `m3_run_queue.py`、`m3_concurrency.py` 及其测试，训练代码与 r3 验收时相同。

M3 里程碑还没有结束：σ 与 SFG 学习率要等开发种子跑完才能选定。

## 2. 已核对

| 项 | 结果 |
|---|---|
| S5 替身命令 | SIGINT、SIGHUP、SIGTERM 后，训练子进程都已退出，另一个工作进程正常接着重跑，没有重复启动 |
| S5 真实训练 | 在单独的 tmux 服务里跑真实作业（30 个仿真进程，输出在 `/tmp`）。关闭窗口和按 Ctrl-C 后，训练进程和仿真进程全部退出，GPU1 回到 38 MiB，没有 `failure.json`；关闭窗口后可以重跑同一个作业 |
| S6 | `--quick` 报告中两边都排除了第一个训练轮，并注明原因 |
| 测试 | `test_m3_queue` 15 项、`test_m3_concurrency` 7 项、`test_m3_select` 10 项，退出码 0 |

## 3. 使用注意

- **停止后等 30 秒再重开。** 旧进程要 5–10 秒收尾，这段时间用同一编号重开会被拒绝，日志里写 `worker already running`。
- **运行期间不要改 `rmpi_square/` 和 `configs/m3_dev/`。** 每个作业启动时才读代码，中途修改会让 15 个作业用的代码不一致。
- 一个作业约占 38 GB 内存，末期推算约 50 GB。

## 4. 第一阶段命令

在脚本打印的命令上加了日志重定向，出错时能看到原因。

```bash
tmux new-session -d -s m3p1_gpu0_w0 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B scripts/m3_run_queue.py --phase 1 --gpu 0 --worker 0 >> runs/M3/logs/worker_p1_w0.log 2>&1"
tmux new-session -d -s m3p1_gpu1_w1 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B scripts/m3_run_queue.py --phase 1 --gpu 1 --worker 1 >> runs/M3/logs/worker_p1_w1.log 2>&1"
tmux new-session -d -s m3p1_gpu1_w2 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B scripts/m3_run_queue.py --phase 1 --gpu 1 --worker 2 >> runs/M3/logs/worker_p1_w2.log 2>&1"
```

机器空闲时再开第 4 个：

```bash
tmux new-session -d -s m3p1_gpu0_w3 "cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B scripts/m3_run_queue.py --phase 1 --gpu 0 --worker 3 >> runs/M3/logs/worker_p1_w3.log 2>&1"
```

## 5. 后续

1. 第一阶段跑完：`m3_select.py --phase 1` 选 σ。
2. 用户在 GPU1 空闲时跑 F4，结果决定一张卡能否放两个 SFG。
3. 第二阶段跑 3 个 SFG 学习率，选定后写 `configs/m4_square.yaml`，并记入 PLAN。
