# M3 交付 r1

日期：2026-12-21。仓库：`/home/minashiki/RMPI`。未执行 `git commit`。未启动任何 100 万步训练。未安装、升级或卸载任何包。

运行环境：conda `RMPI`（`~/anaconda3/envs/RMPI/bin/python`）。计算命令使用 GPU1。

公共环境变量：

```bash
REPO=/home/minashiki/RMPI
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
PY=$HOME/anaconda3/envs/RMPI/bin/python
```

## 1. 文件清单

### 修改
- `Docs/response_matched_policy_improvement/calibrated.py`：仅新增 `action_rms_aim` 与初始步长一行
- `rmpi_square/config.py`、`crn.py`、`eval.py`、`train.py`
- `rmpi_square/methods/common.py`、`fullchain_pg.py`、`es_lowdim.py`、`rmpi_family.py`、`registry.py`
- `tests/test_m1_adapter.py`：M1 回归输出改到 `runs/M3/regression/consistency.json`

工作区里另有 `Docs/PLAN.md` 的未提交改动（M5 候选清单）。这不是本次 M3 改的，交付时保持原样。

### 新建
- `rmpi_square/sfg.py`、`rmpi_square/sfg_critics.py`、`rmpi_square/methods/sfg.py`
- `configs/m3_square.yaml`、`configs/m3_smoke.yaml`、`configs/m3_dev.yaml`、`configs/m3_dev/*`
- `scripts/m3_make_dev_configs.py`、`scripts/m3_dev_commands.sh`、`scripts/m3_select.py`、`scripts/m3_smoke.sh`、`scripts/m3_sfg_timing.py`
- `tests/test_m3_aim.py`、`tests/test_m3_evalset.py`、`tests/test_m3_sfg.py`
- `tasks/M3_delivery_r1.md`

未写入冻结文件 `configs/m4_square.yaml`。开发种子 1M 步尚未跑。

### `calibrated.py` 完整 diff

```diff
diff --git a/Docs/response_matched_policy_improvement/calibrated.py b/Docs/response_matched_policy_improvement/calibrated.py
index f84394c..b5ff319 100644
--- a/Docs/response_matched_policy_improvement/calibrated.py
+++ b/Docs/response_matched_policy_improvement/calibrated.py
@@ -74,7 +74,8 @@ def calibrate(theta: Tensor, directions: list[Tensor], tape: Tape, sigma: float,
               min_ratio: float = 0.5, shrink: bool = True,
               inverse_root: Optional[Tensor] = None,
               replay_gram: Optional[Tensor] = None,
-              action_rms_cap: Optional[float] = None) -> tuple[Tensor, dict]:
+              action_rms_cap: Optional[float] = None,
+              action_rms_aim: float = 1.0) -> tuple[Tensor, dict]:
     """Estimate the projected return derivative and screen the actual update.
 
     Keep theta and directions fixed throughout collection. Use the original
@@ -123,7 +124,7 @@ def calibrate(theta: Tensor, directions: list[Tensor], tape: Tape, sigma: float,
     initial = min(1., param_rms_cap / max(float(rms(delta)), 1e-20))
     if action_rms_cap is not None:
         linear_rms = float(rms(response_cols @ coef))
-        initial = min(initial, action_rms_cap / max(linear_rms, 1e-20))
+        initial = min(initial, action_rms_aim * action_rms_cap / max(linear_rms, 1e-20))
     report.update(snr_proxy=float(e / (v + 1e-12)), first_derivative=float(grad[0]),
                   reason="screen rejected")
     for j in range(halvings + 1):
```

上限检查 `mag <= action_rms_cap * (1 + 1e-6)` 未改。默认 `action_rms_aim=1.0` 时输出与修改前逐位相同。

## 2. 命令与输出摘要

| 命令 | 日志 / 产物 | 结果 |
|---|---|---|
| 参考自检 32 项 | `runs/M3/logs/ref_checks.log` | Ran 32, OK, 2.497s |
| `$PY -B tests/test_m3_aim.py` 等，取行修正后 | `runs/M3/logs/test_m3.log` | aim 2 OK，evalset 2 OK，sfg 10 OK |
| `$PY -B tests/test_m3_sfg.py`，线程与缓冲修正后 | `runs/M3/logs/test_m3_sfg.log` | Ran 11, OK, 5.343s |
| M2 回归 | `runs/M3/logs/test_m2.log` | Ran 19, OK, 239.075s |
| M1 回归 | `runs/M3/logs/test_m1_adapter.log` | Ran 6, OK, 267.141s；`runs/M3/regression/consistency.json` |
| `bash scripts/m3_smoke.sh` | `runs/M3/logs/smoke_all.log` | 7 方法退出码 0 |
| 取行修正后重跑 SFG 冒烟 | `runs/M3/logs/smoke_sfg.log` | 退出码 0 |
| `bash scripts/m3_dev_commands.sh 1` | `runs/M3/logs/dev_commands_phase1.txt` | 只打印，未启动 |
| `$PY -B scripts/m3_select.py --demo-smoke runs/M3/smoke --root runs/M3/select_demo --out runs/M3/select_demo/m4_square.yaml` | `runs/M3/logs/select_demo.log` | 选中 σ=0.07、lr=3e-6 |
| 3k/64k 显存 | `runs/M3/logs/sfg_vram.log`，`runs/M3/timing/sfg/vram.json` | 峰值增长 0 |
| 最终计时 `nohup $PY -B scripts/m3_sfg_timing.py > runs/M3/logs/sfg_timing.log 2>&1 &`，PID 4118778 | `runs/M3/timing/sfg/timing.json` | 完成，无 Traceback |

计时命令使用上面的公共环境变量。超过 10 分钟，按派发说明后台运行。

## 3. C1–C7

**C1.** `calibrated.py` 的 diff 只有新增关键字参数和初始步长那一行。参考自检 32 项通过。

**C2.** `tests/test_m3_aim.py`、`tests/test_m3_evalset.py`、最终版 `tests/test_m3_sfg.py`（11 项）、`tests/test_m2_*.py`（19 项）、M1 回归（6 项）退出码都是 0。

新旧路径对照（同一初始状态、同一索引，4 步 critic+actor）：

- 取行与旧路径逐位相同，覆盖连续多批复用缓冲、表扩容之后、以及 256/128 交替取行
- fused 相对未融合：critic 最大绝对差 `1.112e-06`，target `1.465e-07`，actor `1.490e-08`，属于舍入级，三项提速都保留
- 冻结 critic 权重后，演员梯度与未冻结路径最大绝对差 `0.0`；演员反传不写 critic 权重梯度

**C3.** 七方法冒烟退出码都是 0，日志字段齐全。取行修正后重跑的 SFG 冒烟退出码 0，并写出 `commit_d_committed`。线程与缓冲修正只影响速度，冒烟未再重跑。

**C4.** 最终实现的 SFG 计时完成。开发运行与 M4 的估算和并发方案见第 6 节。

**C5.** `scripts/m3_dev_commands.sh` 打印的每条命令含会话名、环境变量、GPU、输出目录、日志路径。示例见 `runs/M3/logs/dev_commands_phase1.txt`。

**C6.** 选择脚本在冒烟输出上演示通过，写出 `runs/M3/select_demo/m4_square.yaml`。演示把同一份冒烟 `summary.json` 填进 15+3 个格子，所以三个 σ 和三个学习率得分相同，规则取 0.07 与 3e-6。这不是正式开发结果。

**C7.** 偏离见第 7 节。

## 4. SFG 实现细节与实测成本

- 演员只训练 `mlp.6`。ξ=0。采样只对最后一步反传。
- 评论家：10 头，4×512，LayerNorm，输入为冻结特征拼接 112 维请求动作。AdamW，lr 3e-4，weight decay 1e-5，梯度裁剪 1000，τ=0.05。目标为 2 个随机目标头的最小值。成功终止，超时 bootstrap，γ=0.995。
- 两份参数：采集、评估、检查点用已提交 θ；Adam 更新 θ̃。每回合提交一次，δ=0.01。优化器状态保留。
- 探针：暖启动回放无放回最多 256 行，种子 `train_seed*1_000_003+404`。
- 特征表留在主机内存。`PinnedRowGather` 用 4 块循环固定内存，`torch.index_select(..., out=缓冲)` 取行，再 `non_blocking` 传到 GPU；复用前 `Event.synchronize()`。表扩容后按数据指针和形状重建视图。每个 `(batch, dim)` 单独保存缓冲。critic 与 actor 各用一个 gather 实例。
- SFG 初始化时 `torch.set_num_threads(4)`。本机默认是 128。该设置只作用于 SFG 进程。
- 演员反传时关闭 critic 权重的 `requires_grad`。AdamW / Adam 使用 `fused=True`。保持 fp32，关闭 TF32。
- `commit_d` 是投影前距离；`commit_d_committed` 是投影后距离。

最终计时（GPU1，种子 100，U=1）：

| 阶段 | 实测 |
|---|---|
| 起点评估 200 场景 | 84/200，97.1 s |
| 暖启动 3 轮采集 | 12.72 / 12.65 / 12.14 s；环境步合计 28914 |
| 暖启动 critic 2000 次 | 40.80 s，20.40 ms/次 |
| 按 W=28914 外推的暖启动 critic | 589.8 s。旧实现完整跑过 903.14 s / 28914 次，合 31.24 ms/次 |
| 训练第 1 轮，回放 2429 | 采集 12.65 s，更新 339.49 s；critic 23.15 ms，actor 12.23 ms；9575 次 |
| 预填到 68012 决策 | 29.88 s |
| 约 68k 训练轮 | 采集 13.03 s，更新 334.90 s；critic 20.71 ms，actor 11.24 ms；10459 次 |
| torch 峰值显存 | 约 1595 MB。3k 与 64k 假回放测量均为 1584.15 MB，增长 0 |
| 主机 RSS 峰值 | 约 68k 时 14771 MB |

旧实现训练轮 critic 约 31.1–31.9 ms，actor 约 15.8–15.9 ms。镜像版同阶段暖启动 critic 为 19.8 ms，但 64k 时多占约 4.9 GiB 显存，已撤掉。

计时中投影后距离均值：第 1 训练轮 0.009780，约 68k 轮 0.009974，都在 δ=0.01 的 ±5% 内。投影比例 1.0。

## 5. 冒烟统计

配置：`configs/m3_smoke.yaml`，暖启动 1 轮，训练 2 轮，8 个评估场景。SFG 的 U=0.02。

| 方法 | 训练轮 reason / scale | 结束步数 | 冒烟 AUC |
|---|---|---|---|
| frozen | 不更新 | 0 | 0.500 |
| fullchain_pg | accepted / 1.0，1.0 | 4411 | 0.375 |
| sfg | 见下 | 4564 | 0.749 |
| rmpi_iso | accepted / 1.0，1.0 | 4363 | 0.375 |
| rmpi_shared | accepted / 1.0，1.0 | 4387 | 0.375 |
| es_lowdim | accepted / 0.120，0.663 | 4245 | 0.375 |
| rmpi | accepted / 0.989，0.630 | 4414 | 0.500 |

这些 AUC 只说明短程流程走通，不是正式结果。RMPI 第 1 轮 scale=0.9886，说明 `action_rms_aim=0.99` 后第一次即接受。

SFG 冒烟（取行修正后）：

- 暖启动 critic 1600 次，probe=100，32.8 s
- 第 1 轮：q_steps=30，actor_steps=30，commit=4，projection_rate=1.0，d_mean=0.0485，d_committed_mean=0.009999，α_mean=0.220
- 第 2 轮：q_steps=29，actor_steps=29，commit=4，projection_rate=1.0，d_mean=0.0803，d_committed_mean=0.009997，α_mean=0.129
- 提交路径都是 `ratio`。投影后距离都在 0.01 附近

## 6. 耗时估算与并发方案

### 6.1 SFG 一次 100 万步

口径：

- 评估 21 次，每次用本次计时的 97.1 s
- 暖启动采集与缓存用实测；暖启动 critic 用 2000 次外推到 W=28914
- 训练步数 `1_000_000 - 28914 = 971086`
- 每轮步数取两轮实测均值 `(9575+10459)/2 = 10017`，约 97 轮
- 每步更新耗时在小回放 `339.49/9575 = 35.46 ms` 与大约 68k 的 `334.90/10459 = 32.02 ms` 之间，按回放决策数线性插值
- 第 1 训练轮用小回放实测

单作业、GPU1 独占：

`T_sfg = 21×97.1 + 37.51 + 0.65 + 589.8 + 34099.8 = 36767 s = 10.21 h`

若所有训练轮都按较慢的 35.46 ms/步，则为 10.65 h。旧实现按 critic 28–29 ms、actor 15 ms 估过约 13 h。

### 6.2 非 SFG 方法

本次没有重测方法 2、4、5、6、7 的 1M 步耗时。沿用 M2 交付 r2 的 103 轮单作业数字：

- fullchain_pg 3475 s
- rmpi / rmpi_iso / rmpi_shared 各 4274 s
- es_lowdim 5105 s
- frozen 191 s

瞄准系数只改初始步长，不改变这些方法的更新次数。

### 6.3 开发运行

第一阶段 15 个运行，顺序合计

`3 × (3475 + 3×4274 + 5105) = 64206 s = 17.84 h`

按 M2 的 4 并发、慢化 1.391：墙钟约 `17.84 / 4 × 1.391 = 6.20 h`。

第二阶段 3 个 SFG：顺序 `3 × 10.21 = 30.64 h`。每卡 1 个 SFG、两卡并行时，墙钟 `2 × 10.21 = 20.43 h`。

开发两阶段墙钟合计约 `6.20 + 20.43 = 26.63 h`。

### 6.4 M4 的 19 个运行

6 个可训练方法 × 3 种子，加冻结策略。

顺序合计：

`3 × (3475 + 36767 + 3×4274 + 5105) + 191 = 174698 s = 48.53 h`

其中非 SFG 顺序 17.89 h，4 并发约 6.22 h。

### 6.5 并发

- 非 SFG：沿用 M2，每卡最多 2 个作业，两卡共 4 个。6 并发会 OOM。
- SFG：最终实现下，约 68k 决策时 torch 峰值约 1.56 GiB，整卡含 30 个 EGL 进程约 10.7 GiB。双 SFG 同卡未实测。保守按每卡 1 个 SFG。
- M4 保守墙钟：先两卡各跑 SFG，3 个种子需 2 波，`20.43 h`；再 4 并发跑其余，`6.22 h`；合计约 `26.65 h`。
- GPU0 有显示进程，约占 879 MiB。若启动时 GPU0 还有其他计算进程，减少该卡作业数。

## 7. 未完成、存疑与偏离

1. 方法 4/5/7 经受保护的 `Block.finish` 调用 `policy_update.calibrate`。`finish_block` 只在 `action_rms_aim≠1` 时临时注入该关键字，不改 `policy_update.py`。
2. 冒烟 SFG 使用 U=0.02。第 2 轮因信用累计得到 29 次更新。
3. 冒烟暖启动决策 100 < 256，探针用全部 100 行。正式配置暖启动后探针为 256。
4. 计时按续做说明缩短：暖启动 critic 只跑 2000 次并按 W 外推；然后 1 个正常训练轮，预填到约 64k 后再跑 1 轮。外推假设单次 critic 耗时不变。
5. 旧计时曾在 60k 预填崩溃。原因是克隆后 `next_feat` 被清空，且 `_next_feat` 未增长。修复只改 `scripts/m3_sfg_timing.py`：清空 `critic_feat`，走真实 `cache_features`，episode 偏移为 1_000_000 的倍数。未改 `data.py`。
6. 第一次提速曾把特征表镜像到 GPU。64k 时多占约 4.9 GiB，违反 M2 R1-2。已撤掉镜像类及其测试，改为固定内存取行。
7. 取行初版 critic 约 27.9 ms/次。原因是默认 128 个 CPU 线程，以及 critic/actor 共用缓冲导致反复分配。已改为 4 线程、按 batch 分池、critic 与 actor 分实例。最终暖启动 critic 20.40 ms/次。
8. 计时脚本在训练轮后若回放不足 3000，会再预填一次。克隆按当时整表追加，小回放显存点实际是 4858 决策。另一次假回放测量用的是正好 3000 与 64000，峰值增长 0。
9. 非 SFG 的 1M 步耗时沿用 M2 数字，没有在瞄准系数之后重测。
10. 选择脚本演示使用冒烟摘要填表，不能当作开发种子选择结果。
11. 未写入 `configs/m4_square.yaml`，未启动开发种子或 M4 的 100 万步训练，未执行 git commit。
12. 工作区 `Docs/PLAN.md` 有他人留下的未提交改动，本次没有改它。
