# M3 交付 r8

日期：2026-12-22。仓库：`/home/minashiki/RMPI`。未执行 `git commit`。未使用 GPU。未启动真实仿真或训练。未改 `rmpi_square/**`、`configs/**`、`Docs/**`、`runs/**`。未安装、升级或卸载任何包。

本次按 `tasks/M3_review_r11.md` 第 2 节修改 `scripts/m3_direction_probe.py` 与 `tests/test_m3_direction_probe.py`，并新建本文件。测量逻辑、分组、种子、主比较和统计方法未改。测试输出放在 `/tmp/rmpi_m3_r8/`。

运行环境：conda `RMPI`（`~/anaconda3/envs/RMPI/bin/python`）。

```bash
REPO=/home/minashiki/RMPI
export CUDA_VISIBLE_DEVICES=""
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
PY=$HOME/anaconda3/envs/RMPI/bin/python
```

工作前后第一阶段仍在运行：worker `91663`/`92114`/`92775`，训练作业 `183948`/`185289`/`186660`。

## 1. 改动清单

对照 `tasks/M3_review_r11.md` 第 2 节：

1. **空闲等待。** `claim_and_run_groups` 在没有领到组时每 5 秒检查一次，不再用 `idle_rounds > 300` 在约 60 秒后报错退出。全部组完成后才返回。
2. **`prepare.failed`。** 确认 `prepare.json` 不存在之后，`prepare_run` 把后续全部工作放进 `try`。加载模型失败、创建环境失败、采集中断（含 `SystemExit`）以及其他失败都会写 `prepare.failed`。`vec` 尚未创建时不再调用 `close`。
3. **`--print-tmux`。** `mkdir` 之后只删除该输出目录里的 `prepare.failed`。第一个窗口执行 `{ test -f <out>/prepare.json || prepare; } && { chi; worker; }`，整段写入日志。`chi` 与 `worker` 之间用 `;`，`chi` 失败仍会跑 `worker`。其余窗口仍只跑 `worker`，输出同样写入各自日志。`prepare.json` 已存在时第一个窗口跳过 `prepare`，继续 `chi` 和 `worker`。
4. **报告。** 没有任何 `*_0.02` 结果时，不再把 0.02 的配对差写成“缺失”小节。0.02 有结果时仍按探索性列出。
5. **测试。**
   - `test_08`：等到日志出现 `running group`，并确认该组尚未写完，再 `kill -9`；随后检查另一进程接手且 21 组齐全。
   - `test_05`：调用 `compute_group_requests`，同一观测单独计算与放在不同批次中计算的位移一致，正负位移互为相反数。
   - `test_01`：删除无意义的 `assertIs`。
   - 新增 `test_13`（空闲等待超过 60 秒仍不退出）、`test_14`（加载失败、环境失败、`SystemExit` 中断都写 `prepare.failed`，等待中的 worker 立即退出）、`test_15`（`--print-tmux` 含删除失败标志、整段日志重定向、`chi` 与 `worker`）。
   - 测试目录改为 `/tmp/rmpi_m3_r8/`。未放宽原有断言。
6. 删除未使用的 `chi_segment_table`。

## 2. `--print-tmux` 新原文

导入脚本时，stderr 仍可能出现 robosuite 的提示。下面是 stdout 原文。

```
# M3 direction diagnosis. Printed only; nothing is launched.
mkdir -p /home/minashiki/RMPI/runs/M3/logs /home/minashiki/RMPI/runs/M3/diagnosis/r1
rm -f /home/minashiki/RMPI/runs/M3/diagnosis/r1/prepare.failed
tmux new-session -d -s m3diag_gpu1_prep "cd /home/minashiki/RMPI && export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement && { { test -f /home/minashiki/RMPI/runs/M3/diagnosis/r1/prepare.json || /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py prepare --out /home/minashiki/RMPI/runs/M3/diagnosis/r1; } && { /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py chi --out /home/minashiki/RMPI/runs/M3/diagnosis/r1; /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py worker --out /home/minashiki/RMPI/runs/M3/diagnosis/r1; }; } >> /home/minashiki/RMPI/runs/M3/logs/m3_direction_probe_gpu1_prep.log 2>&1"
tmux new-session -d -s m3diag_gpu1_w1 "cd /home/minashiki/RMPI && export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement && { /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py worker --out /home/minashiki/RMPI/runs/M3/diagnosis/r1; } >> /home/minashiki/RMPI/runs/M3/logs/m3_direction_probe_gpu1_w1.log 2>&1"
tmux new-session -d -s m3diag_gpu0_w0 "cd /home/minashiki/RMPI && export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement && { /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py worker --out /home/minashiki/RMPI/runs/M3/diagnosis/r1; } >> /home/minashiki/RMPI/runs/M3/logs/m3_direction_probe_gpu0_w0.log 2>&1"
tmux new-session -d -s m3diag_gpu0_w2 "cd /home/minashiki/RMPI && export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement && { /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py worker --out /home/minashiki/RMPI/runs/M3/diagnosis/r1; } >> /home/minashiki/RMPI/runs/M3/logs/m3_direction_probe_gpu0_w2.log 2>&1"
```

## 3. 测试命令与结果

```bash
$PY -B tests/test_m3_direction_probe.py -v
```

日志：`/tmp/rmpi_m3_r8/test.log`。Ran 15, OK, 374.100s，退出码 0。

覆盖内容：原 12 项 CPU 测试，加上空闲等待不超时、`prepare` 早期失败与中断写失败标志、`--print-tmux` 的日志重定向与 `chi`。`test_08` 在工作进程真正开始跑某一组之后再杀掉该进程。

## 4. 没有验证的部分

- 没有在 GPU 上跑正式 `prepare`，没有启动真实 Square 仿真，也没有实际执行 `--print-tmux` 里的 tmux 命令。
- 没有跑 1000 场景的正式配对仿真。
- GPU 冒烟仍留给第一阶段结束后。
