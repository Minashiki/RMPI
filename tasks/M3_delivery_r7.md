# M3 交付 r7

日期：2026-12-22。仓库：`/home/minashiki/RMPI`。未执行 `git commit`。未使用 GPU。未启动真实仿真或训练。未改 `rmpi_square/**`、`configs/**`、`Docs/**`、`runs/**`。未安装、升级或卸载任何包。

本次只新增 `scripts/m3_direction_probe.py`、`tests/test_m3_direction_probe.py` 和本文件。依据是 `tasks/M3_dispatch_r6.md`、`tasks/M3_diagnosis_addendum.md`、`tasks/M3_review_r10.md` 第 5、6 节，以及 `tasks/M3_diagnosis.md` 第 2.1、2.3、3.2 节。

运行环境：conda `RMPI`（`~/anaconda3/envs/RMPI/bin/python`）。测试输出放在 `/tmp/rmpi_m3_r7/`。

```bash
REPO=/home/minashiki/RMPI
export CUDA_VISIBLE_DEVICES=""
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
PY=$HOME/anaconda3/envs/RMPI/bin/python
```

工作前后第一阶段仍在运行：worker `91663`/`92114`/`92775`，训练作业 `183948`/`185289`/`186660`。

## 1. 文件清单

### 新建
- `scripts/m3_direction_probe.py`：`prepare`、`worker`、`chi`、`report`，以及 `--print-tmux`
- `tests/test_m3_direction_probe.py`：CPU 测试，假环境，不启动 robosuite
- `tasks/M3_delivery_r7.md`

训练代码中的 `train.train_models`、`train.cache_new_episodes`、`rollout.collect_round`、`methods.common.build_old_batch`、`methods.common.make_local_and_full`、`methods.common.isotropic_law`、`policy_update.prepare_block`、`rmpi.writer_basis` / `vjp` / `response` / `critic_gradients`、`calibrated.action_response` 均为导入使用。

## 2. 子命令用法

默认输出目录 `runs/M3/diagnosis/r1/`，可用 `--out` 修改。`prepare` 与 `worker` 在启动前检查当前用户是否有 `rmpi_square.train` 或 `m3_run_queue.py`；有则退出，`--allow-busy` 可跳过。没有 CUDA 时必须显式 `--device cpu`。

```bash
$PY -B scripts/m3_direction_probe.py prepare --out runs/M3/diagnosis/r1
$PY -B scripts/m3_direction_probe.py worker --out runs/M3/diagnosis/r1
$PY -B scripts/m3_direction_probe.py chi --out runs/M3/diagnosis/r1
$PY -B scripts/m3_direction_probe.py report --out runs/M3/diagnosis/r1
$PY -B scripts/m3_direction_probe.py --print-tmux
```

其他常用参数：
- `prepare --n-scenes N`：只用于冒烟，写入 `prepare.json`
- `worker --groups 名字,名字`：只跑部分组
- `worker --scene-set confirm --groups ...`：确认场景，结果写到 `confirm/` 子目录，必须同时给出 `--groups`
- 命令行没有跳过还原核对的开关

组名：
- 默认 21 组：`start`、`start_repeat`、`es_final`、`es_offset`、`es_minus_offset`，以及 `dq|old|new|rand` 在 `0.05` 与 `0.10` 的 `pos`/`neg`，例如 `dq_pos_0.05`
- `0.02` 组名形如 `old_neg_0.02`，只在 `--groups` 点名时运行

`prepare.json` 最后原子写入。目录里已有该文件时，`prepare` 报错退出。`prepare` 失败会写 `prepare.failed`，等待中的 worker 立即退出。

## 3. `--print-tmux` 原文

```
# M3 direction diagnosis. Printed only; nothing is launched.
mkdir -p /home/minashiki/RMPI/runs/M3/logs /home/minashiki/RMPI/runs/M3/diagnosis/r1
tmux new-session -d -s m3diag_gpu1_prep "cd /home/minashiki/RMPI && export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py prepare --out /home/minashiki/RMPI/runs/M3/diagnosis/r1 && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py worker --out /home/minashiki/RMPI/runs/M3/diagnosis/r1 >> /home/minashiki/RMPI/runs/M3/logs/m3_direction_probe_gpu1_prep.log 2>&1"
tmux new-session -d -s m3diag_gpu1_w1 "cd /home/minashiki/RMPI && export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py worker --out /home/minashiki/RMPI/runs/M3/diagnosis/r1 >> /home/minashiki/RMPI/runs/M3/logs/m3_direction_probe_gpu1_w1.log 2>&1"
tmux new-session -d -s m3diag_gpu0_w0 "cd /home/minashiki/RMPI && export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py worker --out /home/minashiki/RMPI/runs/M3/diagnosis/r1 >> /home/minashiki/RMPI/runs/M3/logs/m3_direction_probe_gpu0_w0.log 2>&1"
tmux new-session -d -s m3diag_gpu0_w2 "cd /home/minashiki/RMPI && export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_direction_probe.py worker --out /home/minashiki/RMPI/runs/M3/diagnosis/r1 >> /home/minashiki/RMPI/runs/M3/logs/m3_direction_probe_gpu0_w2.log 2>&1"
```

导入脚本时，stderr 仍可能出现 robosuite 的提示，与现有 FPO 加载路径相同。上面是 stdout 原文。

## 4. 测试命令与结果

```bash
$PY -B tests/test_m3_direction_probe.py -v
```

日志：`/tmp/rmpi_m3_r7/test.log`。Ran 12, OK, 253.312s，退出码 0。

覆盖内容：
1. CPU 真实权重与 `runs/M1/obs_rollout.npz` 复现诊断第 2.3 节前三行、两种切分，误差不超过 0.002；新第二列调用脚本中的 `build_new_second_column`
2. 常目标回退到原第二列
3. `p_c` 对应矩阵乘平均输入 `m` 接近 0
4. 假环境下 `start` 仿真循环与 `evaluate_policy` 逐场景成功和步数相同
5. 幅度匹配相对误差不超过 1e-3；`dq` 使用单一全局比例；反号位移余弦为负
6. `es_offset` / `es_minus_offset` 等于定义；错误哈希与非 `mlp.6` 张量变化时报错
7. 配对统计、Δ+/Δ−/D_odd/D_even 恒等式、共用 bootstrap、缺组报告
8. 两个 worker 进程跑满 21 组；`kill -9` 其中一个后另一个补完；错误 `prep_id` 不算完成
9. χ 与手算一致；最后检查点按步数而不是文件名选取
10. 自启动的假训练进程触发启动保护
11. 还原核对通过/失败；`start_repeat` 不一致写在报告开头；`confirm` 与 `main` 结果分开
12. CPU 真实权重、假环境、小规模 `prepare`/`worker`/`chi`/`report` 端到端

## 5. 没有验证的部分

- 没有在 GPU 上跑正式 `prepare`，因此没有用真实 Square 仿真核对暖启动 `successes`/`env_steps` 和 `round=3` 的 `q_loss`、`v_loss`、`direction_diag`、`trace_ratio`
- 没有跑 1000 场景的正式配对仿真，也没有测真实吞吐
- 没有对 `runs/M3/dev/phase1` 的真实末次检查点跑完整 `chi`；测试只用了假检查点目录
- 没有实际执行 `--print-tmux` 里的 tmux 命令
- GPU 冒烟按派发说明留给第一阶段结束后

## 6. 存疑之处

1. `prepare` 按暖启动采集、critic 训练和 `begin_round` 还原第一轮，但没有复现 `train.py` 在暖启动前的第 0 步评估。暖启动种子和 critic 采样器都是独立生成器，预期不影响还原数字；若 GPU 冒烟对不上，应先补上这次评估再查。
2. 拟合与新第二列使用的 `d` 是两个 Q 在干净动作处的平均梯度，没有再做 `writer_basis` 内部的 RMS 归一化。旧批和参考批使用同一未缩放的 `d`。
3. 按回合等权的 χ 先在回合内对决策平均，再让每个回合等权。仿真用的 `D̄` 仍是决策点等权均值。
4. `n_scenes < 120` 时，`start_repeat` 跑完全部场景。
5. 测试通过环境变量 `M3_PROBE_TEST_FAKE_ENV=1` 启用假环境；正式命令不设置该变量。
6. 诊断第 2.3 节复现时，QR 使用 float32 高斯矩阵。改成 float64 后第三行对不上表中数字。
7. `--print-tmux` 为每条命令新建一个 tmux session，而不是挂到同一个 session 的多个 window。整段仍可一次复制执行。
