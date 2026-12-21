# M3 交付 r5

日期：2026-12-21。仓库：`/home/minashiki/RMPI`。未执行 `git commit`。未启动任何 100 万步训练。未启动真实开发队列。未启动 F4 正式实测，也未运行 `m3_concurrency.py --quick`。未安装、升级或卸载任何包。本次只改 `scripts/m3_concurrency.py`、`scripts/m3_run_queue.py`、`scripts/m3_select.py`、`tests/test_m3_concurrency.py`、`tests/test_m3_queue.py`、`tests/test_m3_select.py`，并新建本文件。

运行环境：conda `RMPI`（`~/anaconda3/envs/RMPI/bin/python`）。测试全程 `CUDA_VISIBLE_DEVICES=""`，未占用 GPU。第一阶段 3 个工作进程和 3 个训练作业在本次工作前后都在运行：worker `91663`/`92114`/`92775`，训练 `91667`/`92118`/`92778`。

公共环境变量：

```bash
REPO=/home/minashiki/RMPI
export CUDA_VISIBLE_DEVICES=""
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
PY=$HOME/anaconda3/envs/RMPI/bin/python
```

测试输出、日志和锁文件放在 `/tmp/rmpi_m3_r5/`。

## 1. 改动清单

### 修改
- `scripts/m3_concurrency.py`：协议号改为 `r5`。新增第一段 `solo_sfg`（SFG 3e-6、完整暖启动 critic、2 个训练轮、不评估），启动门槛与 `solo_rmpi` 相同。四段顺序为 `solo_sfg`、`solo_rmpi`、`sfg_rmpi`、`sfg_sfg`。SFG 减速比以本次 `solo_sfg` 为基准，r1 数字只作参考。被脚本停掉的伴跑作业记录 `stop_t`；若最后一行日志之后仍处于训练轮，把 `[最后一行到达, stop_t]` 计入忙碌区间，该未完成轮次不进入平均。第三段主测固定 `main_3e-6`、种子 100、2 轮；伴跑标签 `companion_<lr>_s<seed>`，最多 4 轮，主测结束后停掉。伴跑学习率和种子由 `--companion-lr`、`--companion-seed` 指定，默认 3e-5 和 100。减速比只取自主测；伴跑只报告 `q_loss`、`abs_q_mean`、`commit_d_mean`、`commit_paths`。伴跑中途退出时报告原因和时刻，主测按实际重叠统计。暖启动 critic 与对方忙碌区间重叠达到 90% 即计入，并写出实际占比；训练轮仍要求整轮重叠。报告增加整轮墙钟及减速比、critic/actor 每步减速比、`sim_s`/`infer_s`/`cache_s` 减速比、按公式推算的 100 万步同卡时长（评估减速沿用 M2 的 1.588）、两张卡当前总显存与空闲显存，以及第三段整卡显存峰值。`status.json` 记录伴跑学习率和种子；已完成的第三段只有两者都一致才跳过。`stop_process_tree` 把僵尸进程视为已退出，并回收直接子进程，不再固定等满 30 秒。
- `scripts/m3_run_queue.py`：先等资源，再领取作业；等待期间不持有作业锁或 SFG 名额。新增不可继承的全局 `startup.lock`，包住复查资源、领取、启动和最多 60 秒的内存分配等待；作业提前结束则立即放开。启动锁不传给训练子进程，工作进程被 `kill -9` 后锁自动释放。等启动锁期间收到停止信号会退出。`config.json`、`summary.json` 为空、不是合法 JSON、不是字典或读不了时，当作没跑完并重跑，不崩溃。作业锁、SFG 名额锁、工作进程锁的文件名和加锁方式不变。命令行参数、`--print-tmux` 内容和现有中断行为不变。资源覆盖文件现在可以按卡给出空闲显存，供测试使用。
- `scripts/m3_select.py`：第二阶段检查加入同一 σ 的第一阶段 `rmpi` 目录。第 0 步逐场景评估和第一轮暖启动都要与该目录逐位相同。只剩 1 个未淘汰学习率时也核对。该目录缺失时报错退出。

### 新建
- `tasks/M3_delivery_r5.md`

## 2. 改过的断言

没有删除或放宽现有断言。现有测试的断言原文都保留。

因批准行为而改动的测试准备如下，断言本身未改：

1. `tests/test_m3_select.py` 里原有的第二阶段用例现在会写入同一 σ 的第一阶段 `rmpi` 目录。否则新检查会因目录缺失而失败。原断言未改。
2. `tests/test_m3_queue.py` 在测试未自行指定 `M3_QUEUE_RESOURCE_FILE` 时，写入 `/tmp/rmpi_m3_r5/queue_default_resources.json`，给出足够的主机内存和显存。第一阶段训练占用 GPU0 后，实测空闲显存约 7265 MiB，低于脚本的 11 GiB 门槛；若不覆盖，原有用例会一直等真实显存。等待低内存、GPU0 显存不足、三工作进程内存只够一份等用例仍使用各自的覆盖文件。原断言未改。
3. `tests/test_m3_queue.py` 的“内存只够 1 个作业”用例里，替身在结束时把主机可用内存恢复为 65 GB，这样后续作业还能启动，同时峰值仍须保持为 1。原断言 `peak == 1` 未改。

新增测试：
- 测速：复制 `runs/M3/timing/concurrency_quick/` 的原始时间记录到 `/tmp/rmpi_m3_r5/`，确认第二段 SFG 第 2 轮计入；重叠占比 90% 上下两种情况；伴跑中途退出后主测不算单跑；未完成轮次不计入平均；停止替身进程不到 5 秒；两个作业都用 3e-6 但种子不同；更换伴跑学习率或种子后第三段不被跳过。
- 排队：GPU0 显存不足时 GPU1 跑完全部 15 个作业；3 个工作进程同时启动而内存只够 1 个时不会同时放行；四种损坏结果文件会重跑；r4 版脚本与新版同时运行时 15 个作业不重复、不遗漏；等启动锁时收到信号能退出。
- 选参：第二阶段起点与第一阶段不同时报错；只剩 1 个学习率时仍检查；第一阶段 `rmpi` 目录缺失时报错。

## 3. 测试命令与结果

```bash
$PY -B tests/test_m3_select.py
$PY -B tests/test_m3_concurrency.py
$PY -B tests/test_m3_queue.py
```

| 命令 | 日志 | 结果 |
|---|---|---|
| `$PY -B tests/test_m3_select.py` | `/tmp/rmpi_m3_r5/test_m3_select.log` | Ran 13, OK, 0.311s，退出码 0 |
| `$PY -B tests/test_m3_concurrency.py` | `/tmp/rmpi_m3_r5/test_m3_concurrency.log` | Ran 13, OK, 1.577s，退出码 0 |
| `$PY -B tests/test_m3_queue.py` | `/tmp/rmpi_m3_r5/test_m3_queue.log` | Ran 20, OK, 67.554s，退出码 0 |

未运行 `m3_concurrency.py --quick`、`m3_smoke.sh`、`tests/test_m3_failure.py`、`tests/test_m3_sfg.py` 以及 M1、M2 测试。

工作结束后 `git status` 中，本次改动是上述 6 个脚本与测试文件，以及本交付文件。`tasks/M3_dispatch_r5.md`、`tasks/M3_review_r6.md`、`tasks/M3_recheck_r2.md` 在本次开始前就已是未跟踪文件，没有改它们。

## 4. F4 命令与预计时长

正式实测没有启动。`--print-tmux` 打印的命令是：

```bash
tmux new-session -d -s m3_f4_concurrency "mkdir -p /home/minashiki/RMPI/runs/M3/logs && cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_concurrency.py > /home/minashiki/RMPI/runs/M3/logs/m3_concurrency.log 2>&1"
```

按 `tasks/M3_review_r6.md`，正式实测应让伴跑也用 3e-6、种子 101，避免两边完全同步。对应命令：

```bash
tmux new-session -d -s m3_f4_concurrency "mkdir -p /home/minashiki/RMPI/runs/M3/logs && cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_concurrency.py --companion-lr 3e-6 --companion-seed 101 > /home/minashiki/RMPI/runs/M3/logs/m3_concurrency.log 2>&1"
```

若不传这两个参数，伴跑默认是 3e-5、种子 100。主测始终是 3e-6、种子 100。

正式脚本使用 `configs/m3_square.yaml`：30 环境、完整暖启动 critic、关闭评估。`solo_sfg` 与 `solo_rmpi` 启动前要求主机可用内存至少 60 GB、GPU1 空闲显存至少 11.5 GiB；后两段至少 110 GB 和 22 GiB。不足则跳过该段并在最后以非零退出。协议号是 `r5`。输出目录是 `runs/M3/timing/concurrency/`。

预计时长：新增的 `solo_sfg` 含完整暖启动 critic 和 2 个训练轮，大约再加 25–40 分钟。其余三段仍大约 1.5–2 小时。合计大约 2–2.5 小时。若 GPU 上仍有其他负载，实际时间会更长。

100 万步同卡时长公式写在报告里：

```text
T_1M = T_warmup_collect_solo * s_collect
     + T_warmup_critic_solo * s_warmup_critic
     + N_train * (T_collect_round_solo * s_collect
                 + T_critic_or_train_solo * s_critic
                 + T_actor_or_update_solo * s_actor
                 + T_other_round_solo)
     + 21 * 95.287 * 1.588
```

评估次数按第 0 步加之后每 5 万步一次，共 21 次。单次评估 95.287 s 和减速 1.588 来自 `tasks/M2_delivery_r2.md`：4 路并发 200 场景评估均值 151.313 s / 单跑 95.287 s。

## 5. 没有验证的部分

- 没有运行 `--quick` 或正式 F4，因此没有新的同卡减速比、整卡显存峰值或 100 万步推算数字。
- 没有用新队列脚本接管正在运行的第一阶段作业。
- 伴跑中途退出、90% 暖启动重叠、停止后忙碌区间延长，是用已有 `--quick` 时间记录和构造数据验证的，不是现场训练。
- 报告里的两卡当前显存和第三段整卡峰值，要等正式 F4 跑完才会有实测值。

## 6. 存疑之处

1. `--print-tmux` 仍只打印不带伴跑参数的命令。正式实测若按审查 r6 使用 3e-6 / 种子 101，需要手工加上 `--companion-lr 3e-6 --companion-seed 101`。
2. `--quick` 里除第三段主测和伴跑外，其余作业仍用种子 0。第三段主测固定种子 100。
3. 若被停掉的作业最后一行是暖启动或暖启动 critic，脚本也会把随后到 `stop_t` 的区间计入忙碌。派发原文写的是“仍处于训练轮”。
4. `rmpi` 的 100 万步推算没有单独的 critic/actor 每步减速比，这两项暂用整轮墙钟减速比。
5. 队列测试在信号中断等用例里仍有未关闭管道的 `ResourceWarning`，断言和退出码都通过。
6. 工作进程被 `kill -9` 时仍不停止训练子进程，子进程继续占着作业锁。这是按原行为保留的。
7. 未执行 git commit。
