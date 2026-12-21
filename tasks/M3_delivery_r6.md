# M3 交付 r6

日期：2026-12-21。仓库：`/home/minashiki/RMPI`。未执行 `git commit`。未启动仿真或训练。未运行 `m3_concurrency.py --quick`。未使用 GPU。未改 `scripts/m3_run_queue.py`、`scripts/m3_select.py`、`rmpi_square/`、`configs/`、`Docs/`、`runs/`。

本次只改 `scripts/m3_concurrency.py`、`tests/test_m3_concurrency.py`，并新建本文件。依据是 `tasks/M3_review_r7.md` 第 3 节。第 4 节只记录，没有改。

运行环境：conda `RMPI`（`~/anaconda3/envs/RMPI/bin/python`）。测试输出放在 `/tmp/rmpi_m3_r6/`。

```bash
REPO=/home/minashiki/RMPI
export CUDA_VISIBLE_DEVICES=""
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
PY=$HOME/anaconda3/envs/RMPI/bin/python
```

工作前后第一阶段仍在运行：worker `91663`/`92114`/`92775`，训练作业 `140953`/`141349`/`141836`。

## 1. 改动

### `scripts/m3_concurrency.py`
- `still_in_train_round()` 改为数 `events` 里 `phase == "train"` 的行数。达到 `max_rounds` 才算跑完。不再用 `row["round"] >= max_rounds`。正式配置训练轮编号从 3 开始，伴跑最多 4 轮时编号是 3、4、5、6。
- 等待主测期间同时检查伴跑进程。第一次发现伴跑已退出时记下时刻，`companion_exit_t` 和 `end_t` 都用这个值。伴跑自己跑完 4 轮后退出时也一样。主测结束后才发现伴跑已退出的旧写法已去掉。

### `tests/test_m3_concurrency.py`
- 现有断言没有删除或放宽。
- 测试临时目录改为 `/tmp/rmpi_m3_r6/`。
- 新增：正式编号（暖启动 0、1、2，训练轮从 3 开始，伴跑 `max_rounds=4`）下，伴跑完成 1、2、3 个训练轮后被停掉，尾段都计入，主测两轮都被采用；完成 4 轮后尾段不计入。
- 新增：替身进程里伴跑先退出、主测晚几秒结束。记录的退出时刻与伴跑真实退出时刻相差不超过 1 秒。退出码 0 和非 0 各测一次。

## 2. 测试命令与结果

```bash
$PY -B tests/test_m3_concurrency.py
```

日志：`/tmp/rmpi_m3_r6/test_m3_concurrency.log`。Ran 16, OK, 10.268s，退出码 0。

未重跑排队和选参测试。未运行 `--quick`。

## 3. 没有验证的部分

- 没有用真实 SFG 训练复现正式编号下的停伴跑路径。
- 没有运行 `--quick` 或正式 F4。
- 伴跑退出时刻是用 sleep 替身进程测的，不是训练进程。
