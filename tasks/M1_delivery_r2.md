# M1 交付 r2：Square 图像检查点接入、原协议基线与可微采样器一致性

日期：2026-12-20。环境：conda `RMPI`（Python 3.12.16）。GPU：`CUDA_VISIBLE_DEVICES=1`。渲染：`MUJOCO_GL=egl`，`MUJOCO_EGL_DEVICE_ID=1`，`__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json`。`WANDB_MODE=disabled`。

本文件在 `tasks/M1_delivery_r1.md` 基础上更正审查指出的事实与文档缺口。本轮只改文档和锁定文件，未改代码，未重跑评估或测试。主评估数字仍是 r1 的一次报告：**88/200 = 44.0%**，Wilson 95% 区间 **[37.30%, 50.93%]**。

## 0. 本轮改动与验证

本轮只新建或修改：

- `env/INSTALL.md`
- `env/robosuite_textures.sha256`（新建，30 个 PNG）
- `tasks/M1_delivery_r2.md`（本文件；未改 `tasks/M1_delivery_r1.md`）

未改：`rmpi_square/`、`tests/`、`scripts/`、`runs/`、`third_party/`、`checkpoints/`、`Docs/`、`.gitignore`、其他 `tasks/` 文件、git 配置。未执行 `git commit`。临时文件只放在 `/tmp/rmpi_m1_fix/`。

验证命令与输出摘要：

| 命令 | 输出摘要 |
|---|---|
| `( cd /home/minashiki/RMPI && sha256sum -c env/robosuite_textures.sha256 )` | 当前 `third_party` 中 30 个 PNG 全部 `OK` |
| 在 `/tmp/rmpi_m1_fix/` 按 `env/INSTALL.md` 第 0 节取官方 robosuite `75a4c9f4d242c1b7fe7c7fc247b564ec5d8550a2`，把 `robosuite/models/assets/textures/*.png` 复制到 `/tmp` 下的 vendored 相对路径（未写入正在使用的 `third_party`） | clone 成功，HEAD `75a4c9f4`，复制 30 个 PNG |
| `sha256sum -c` 对照 `env/robosuite_textures.sha256` 的哈希（路径改写到 `/tmp/rmpi_m1_fix/`） | 30/30 `OK` |
| 再次 `( cd /home/minashiki/RMPI && sha256sum -c env/robosuite_textures.sha256 )` | 正在使用的 30 个 PNG 仍全部 `OK`，哈希与执行前相同 |
| `( cd checkpoints/fpo && sha256sum -c ../../env/checkpoints.sha256 )` | 19 个文件全部 `OK` |

`env/INSTALL.md` 本轮写入：纹理补丁的可执行命令与 `sha256sum -c`；两次 clone 后切到 `env/third_party.lock` 的 commit；`matplotlib==3.11.2`、`seaborn==0.13.2`、`tyro==1.0.17`、`gdown==5.2.0`、`imageio-ffmpeg==0.6.0`；第 6 节检查点校验；绝对路径改为 `REPO=$(pwd)`。

## 1. 新建与修改的文件

M1 可改范围内新建：

- `env/third_party.lock`
- `env/INSTALL.md`
- `env/requirements-lock.txt`
- `env/checkpoints.sha256`
- `env/lerobot_requirements.filtered.txt`
- `env/robosuite_textures.sha256`（r2 新增）
- `rmpi_square/fpo_policy.py`
- `tests/test_m1_adapter.py`
- `scripts/m1_eval_baseline.py`
- `scripts/m1_collect_obs.py`
- `scripts/m1_throughput.py`
- `scripts/m1_throughput_extra.py`
- `tasks/M1_delivery_r1.md`
- `tasks/M1_delivery_r2.md`

下载与运行产物（gitignore 目录）：

- `third_party/fpo-control/`（clone + dexmimicgen）
- `checkpoints/fpo/`
- `runs/M1/`

第三方 Python 源码未改，无 `env/patches/`。FPO 仓库中的 vendored robosuite 缺少 `models/assets/textures/*.png`，从官方 robosuite `75a4c9f4d242c1b7fe7c7fc247b564ec5d8550a2` 拷回 30 个 PNG，否则 Square 无法打开 `light-gray-floor-tile.png`。r2 把该步骤写成可执行命令，并用 `env/robosuite_textures.sha256` 锁定哈希。

未改：`Docs/**`、`.gitignore`、`tasks/M1_dispatch.md`、git 配置。未执行 `git commit`。未下载 Hugging Face 数据集：归一化统计已在检查点 `model.safetensors` 中。

## 2. 运行过的命令与输出摘要

公共环境（r1 实测时使用；r2 的 `INSTALL.md` 已改为相对仓库根目录）：

```bash
conda env: RMPI
CUDA_VISIBLE_DEVICES=1
MUJOCO_GL=egl
MUJOCO_EGL_DEVICE_ID=1
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
WANDB_MODE=disabled
PYTHONPATH=/home/minashiki/RMPI:/home/minashiki/RMPI/third_party/fpo-control/manipulation_experiments:/home/minashiki/RMPI/Docs/response_matched_policy_improvement
PY=~/anaconda3/envs/RMPI/bin/python
```

安装命令按实际顺序写在 `env/INSTALL.md`。torch 首次因校园网代理下载 `nvidia-cufft-cu12` 不完整失败，网络恢复后用 `--resume-retries 10` 重装成功。`matplotlib` 曾把 numpy 升到 2.5.5，随即钉回 FPO 的 `numpy==1.26.4`。

| 命令 | 输出摘要 |
|---|---|
| `git clone --recurse-submodules https://github.com/amazon-far/fpo-control.git third_party/fpo-control` | HEAD `8f460e4415a2a6debfbeb689093f5e36140bd178` |
| clone dexmimicgen 到 `manipulation_experiments/thirdparty/dexmimicgen` | HEAD `940e8a1b3ad70eb1925ada6b364b197de6bb2af9` |
| `$PY -c 'import torch, robosuite; from src.flow_model import FlowMatchingPolicy; from eval_checkpoint import load_policy'` | torch `2.7.1+cu128`，numpy `1.26.4`，robosuite `1.5.1` |
| `gdown --folder` Google Drive 检查点目录 | 整夹下载；`trc7rbt0_step_110000` 的 sha256 与 `env/checkpoints.sha256` 一致 |
| `$PY scripts/m1_eval_baseline.py --num-episodes 2 --num-envs 2 --output-dir runs/M1/smoke_eval` | 冒烟：1/2 成功，800 步，15.95 s |
| `$PY scripts/m1_collect_obs.py --num-obs 256 --num-envs 8 --output runs/M1/obs_rollout.npz` | 保存 256 条真实 rollout 观测 |
| `nohup ... $PY scripts/m1_eval_baseline.py --num-episodes 200 --num-envs 30 --n-action-steps 16 --zero-sampling True --output-dir runs/M1/eval_main --save-obs 256 > runs/M1/logs/eval_main.log` PID 3641967 | 88/200，平均长度 338.1，267.89 s，270.56 env-steps/s |
| 同上，`--zero-sampling False --output-dir runs/M1/eval_supp_a` PID 3649366 | 64/200，平均长度 350.325，254.32 s |
| 同上，`--n-action-steps 8 --zero-sampling True --output-dir runs/M1/eval_supp_b` PID 3663897 | 68/200，平均长度 350.06，254.50 s |
| `$PY -u tests/test_m1_adapter.py` PID 3660964 | 6 tests，266.69 s，退出码 0 |
| `nohup ... $PY -u scripts/m1_throughput.py --avg-episode-length 338.1 > runs/M1/logs/throughput.log` PID 3670217 | 见第 3.7 节 |
| `$PY -u scripts/m1_throughput_extra.py` | 30 环境 12000 步：512.54 env-steps/s |

评估入口是本地包装脚本，而不是直接跑 `eval_checkpoint.py --load-ema True`：后者用无 `weights_only` 的 `torch.load` 读 `optimizer.pt`（`eval_checkpoint.py:454`）。包装脚本复用 FPO 的 `load_policy`、`create_vectorized_env` 与 `select_action`，EMA 用 `torch.load(..., weights_only=True)` 加载。图像键按 `eval_checkpoint.py:529-541` 从 `observation.images.agentview` 映射为 `agentview`。

本轮未重跑上表中的评估、测试或吞吐脚本。

## 3. 验收 A1–A6

### A1 环境与锁定文件

通过。`RMPI` 中可 import torch、robosuite、`FlowMatchingPolicy`、`eval_checkpoint.load_policy`、`create_vectorized_env`。锁定文件：

- `env/requirements-lock.txt`：`pip freeze`，含 `torch==2.7.1+cu128`、`numpy==1.26.4`
- `env/INSTALL.md`
- `env/third_party.lock`
- `env/checkpoints.sha256`
- `env/robosuite_textures.sha256`（r2 新增）

网络恢复后复核：fpo-control / IsaacLab / whole_body_tracking / dexmimicgen 哈希与 lock 一致；`trc7rbt0` 三个文件 sha256 与记录一致。r2 复核：30 个纹理 PNG 与 `env/robosuite_textures.sha256` 一致；检查点目录 `sha256sum -c` 全部 `OK`。

### A2 原协议主评估

通过。设置：`sampling_steps=10`，`horizon=16`，`n_action_steps=16`，`zero_sampling=True`，EMA，仅 agentview，200 回合，30 并行环境。

| 项目 | 数值 |
|---|---|
| 成功数 | **88/200** |
| 成功率 | 0.44 |
| Wilson 95% | **[0.372977, 0.509285]** |
| 平均回合长度 | 338.1 |
| 墙钟 | 267.89 s |
| 总环境步 | 72480 |
| 日志 | `runs/M1/logs/eval_main.log`，`runs/M1/eval_main/summary.json` |

补充（各 200 回合，未挑选）：

| 设置 | 成功数 | Wilson 95% | 平均长度 | 墙钟 |
|---|---|---|---|---|
| (a) `zero_sampling=False`，`n_action_steps=16` | 64/200 | [0.259264, 0.387520] | 350.325 | 254.32 s |
| (b) `n_action_steps=8`，`zero_sampling=True` | 68/200 | [0.277914, 0.408116] | 350.06 | 254.50 s |

代码默认、文档未另给的值：

- 评估种子：`None`（`eval_checkpoint.py:84`）。本包装脚本同样默认 `None`。
- Square 最大回合步数：400（`src/dexmg_env.py:115`）。
- `eval_checkpoint.py` 自身默认 50 回合、2 环境（`:70-73`）；200/30 取自 `scripts/eval_base_policies.sh:50-53` 与派发说明。
- 检查点自身 `n_action_steps=8`（`policy/config.json:31`）。主评估按派发与 Square 微调脚本改为 16（`scripts/skypilot/launch_main_benchmark.sh:75`）。

**r2 补注（口径）**：FPO 原入口 `eval_checkpoint.py` 的主报告是逐环境成功率的平均值（`:287-291`、`:585`）；合并口径只出现在第 296 行日志。本里程碑按派发要求报告合并口径 **88/200**。该取法（30 环境连续运行，取最先完成的 200 回合）约偏高 1.4 个百分点（`tasks/M1_review_r1.md` R1-2、`tasks/M1_recheck_r1.md`）。扣除该偏差后，起点仍在 15%–75% 门槛内。M1 不重跑。

### A3 一致性检查数值

观测：`runs/M1/obs_rollout.npz`，256 条真实 rollout。完整 JSON：`runs/M1/consistency.json`。测试日志：`runs/M1/logs/test_m1_adapter.log`。

1. **零更新一致**（阈值 1e-5）：256 条观测上，归一化动作最大绝对误差 **0.0**；反归一化环境动作最大绝对误差 **0.0**。把原生 `predict_action_chunk` 反演回归一化动作后，最大绝对误差 `9.54e-7`。满足。
2. **闭环一致**（阈值 1e-4，10 个种子 0–9）：FPO 包装器 `seed()` 是空操作（`src/dexmg_env.py:279-283`），robosuite 自身接受 `seed`（`robosuite/environments/base.py:141-142`）。测试在 `robosuite.make` 传入 seed 后，原生路径重复两次的动作最大差 **0.0**，成败全部相同。适配器路径对原生路径的逐步动作最大差 **0.0**，10 个种子成败全部相同。满足。未播种时模拟器本身不可重复，该差异来自环境而不是适配器。
3. **全链 JVP 对中心差分**：fp32 三个方向最佳步长相对误差分别为 0.002537、0.002426、0.002456，最差值 **0.002537 > 1e-3**。按 spec 补报 fp64：冻结 ViT 仍在 fp32 上 encode，速度 MLP 与 Euler 积分在 fp64。ViT 不能直接跑 fp64 的源码原因是 `src/vit.py:152` 的 `sdp_kernel(enable_math=False)`，它强制 flash / mem-efficient SDPA，CUDA 上没有对应的 float64 kernel。fp64 最差最佳步长相对误差 **9.85e-11 ≤ 1e-3**。fp32 未达标，fp64 达标。
4. **伴随一致**：fp32 相对误差 `7.03e-7`；fp64 相对误差 **`7.56e-14` ≤ 1e-5**。满足。
5. **局部 VJP**：fp32 最差最佳步长相对误差 **0.004154 > 1e-3**；fp64 **1.28e-11 ≤ 1e-3**。三个方向 \(\|J_{\mathrm{last}} p\|/\|J p\|\) 为 0.200、0.188、0.174（诊断量，无通过阈值）。
6. **state_dict**：检查结束后与加载时逐元素相同，最大绝对差 **0.0**。

可训练参数：`mlp.6.weight`、`mlp.6.bias`，**p = 114800**。`h=16`，`d_a=7`，**D = 112**。

### A4 吞吐与耗时估算

| 测量 | 数值 |
|---|---|
| 30 环境、含渲染、原生推理，2010 步稳态 | **1218.80** env-steps/s（`runs/M1/throughput.json`） |
| 同上，12000 步复核 | **512.54** env-steps/s（`runs/M1/throughput_extra.json`） |
| 主评估 72480 步含回合重置 | 270.56 env-steps/s |
| 单环境 2000 步 | **76.55** env-steps/s |
| B=30 encode | 0.969 ms |
| B=30、K=10 `sample` | 5.532 ms |
| B=30 一次完整推理 encode+sample | 6.501 ms |
| N=32、2 方向全链 JVP | 47.50 ms |
| N=32 局部 VJP | 19.91 ms |
| 32 条轨迹 × 21 决策（338.1/16）全链 JVP 重放 | 25.18 ms |
| 同上规模 encode+sample | 10.84 ms |

2010 步窗口只有 1.65 s，数字偏高。r1 正式估算采用 12000 步的 512.54 env-steps/s；主评估 270.56 作为含频繁重置的保守对照。

单方法、单种子、100 万环境步（`n_action_steps=16`，30 环境），r1 原估算如下，供对照，**不能作为 M4 排期依据**：

- 仿真+渲染+推理墙钟 \(T_{\mathrm{roll}} = 10^6 / 512.5419 = 1951.06\) s
- 策略推理：每个环境步对应一次决策的 \(1/16\)，batch=30 时批次数 \(= 10^6 / (16 \times 30) = 2083.33\)，\(T_{\mathrm{infer}} = 2083.33 \times 0.006501 = 13.54\) s
- 仿真（含渲染，扣除推理）\(T_{\mathrm{sim}} = 1951.06 - 13.54 = 1937.52\) s
- RMPI 额外计算：假设每 1600 环境步更新一次（`scripts/skypilot/launch_main_benchmark.sh:68`），共 625 次。每次计 32 轨迹得分重放 + N=32 两方向全链 JVP + 局部 VJP：\(0.02518+0.04750+0.01991=0.09259\) s。\(T_{\mathrm{RMPI}} = 625 \times 0.09259 = 57.87\) s
- 单作业合计 \(T = 1951.06 + 57.87 = 2008.93\) s ≈ **33.5 min**

两张卡并行：6 个训练方法 × 3 种子 = 18 个作业，每卡一次跑 1 个作业，共 9 波。\(T_{\mathrm{2gpu}} = 9 \times 2008.93 = 18080.36\) s ≈ **5.02 h**。再加一次冻结 200 回合评估（主评估实测 267.89 s），总计 ≈ **5.10 h**。

若改用主评估端到端 270.56 env-steps/s：单作业约 62.6 min，18 作业两卡约 9.4 h，再加冻结评估约 9.5 h。评论家训练尚未实现，未计入。

**r2 补注（估算局限，M1 不重算）**：

- 环境失去同步后，长程稳态吞吐约 **270 env-steps/s**（主评估 270.56；复核第 2 波约 296）。原估算采用的 **512.54** 偏高：该 12000 步窗口仍处在 30 个环境同步启动、失败回合在第 400 步一起重置的阶段。
- `data_collection_steps` 是每个环境的步数（`finetune_online_rl.py:949`：`iteration * data_collection_steps * num_envs`）。原估算把它按总步数处理，得到 625 次更新，有误。
- 原估算也没有计入训练期的定期评估。
- M4 预算将在 M2 用真实训练循环重测。

### A5 事实清单

见第 4 节。

### A6 测试退出码

通过。`~/anaconda3/envs/RMPI/bin/python -u tests/test_m1_adapter.py` 退出码 **0**，`Ran 6 tests in 266.686s` / `OK`。未放宽阈值。fp32 的 JVP/局部 VJP 未达 1e-3，按 spec 以 fp64 结果作为该项数值；fp64 达到阈值。本轮未重跑该测试。

## 4. 事实清单

- **动作维度与通道**：动作维数 7（`policy/config.json:115-117`；环境从 `env.action_dim` 读取，`src/dexmg_env.py:191-193`）。Panda 默认控制器 `OSC_POSE`（`thirdparty/robosuite/robosuite/controllers/config/robots/default_panda.json:6`）：通道 0–2 为末端 Δx/Δy/Δz，3–5 为轴角 Δrx/Δry/Δrz，输入范围 [-1, 1] 后线性映射到 ±0.05 m / ±0.5 rad（同文件 `:7-10`）。通道 6 为平行夹爪，`dof=1`（`robosuite/models/grippers/panda_gripper.py:65-66`）。控制频率 20 Hz（`src/dexmg_env.py:156`）。`dexmg_env.py:53-65` 的通道说明是双臂 Inspire 手，不适用于 Square。
- **夹爪通道 6**：`panda_gripper.py:54-57` 对输入取 `np.sign`，按符号每步开或合（`speed=0.2`：正号每步闭合 0.2，负号每步打开 0.2）。`np.clip(..., -1, 1)` 作用在累积后的内部状态 `current_action` 上，不是对策略输出做线性裁剪。
- **动作归一化**：`ACTION` 为 `MEAN_STD`（`policy/config.json:4-8`）。反归一化 \(x \cdot \sigma + \mu\)（`lerobot/common/policies/normalize.py:240-245`）。统计量在检查点 `unnormalize_outputs.buffer_action.{mean,std}`，shape `[7]`。实测 mean `[0.0966, 0.0283, -0.0369, 0.00069, 0.00214, 0.00444, -0.0177]`，std `[0.2821, 0.2310, 0.2645, 0.0281, 0.0562, 0.1062, 0.9998]`。因此不必再下数据集。
- **推理裁剪**：本检查点 `transported_clip_value=null`（`policy/config.json:42`），速度场不裁剪（`src/flow_model.py:301-303`）。策略在 `predict_action_chunk` 中反归一化后直接返回，无动作 clip（`src/flow_model.py:332-335`）。环境动作空间声明为 [-1, 1]（`src/dexmg_env.py:193`）。OSC 在 `scale_action` 中把输入 clip 到 [input_min, input_max]=[-1, 1]（`robosuite/controllers/parts/controller.py:165`；`default_panda.json:7-8`）。夹爪通道见上条，按 `np.sign` 执行。
- **观测**：策略图像键 `observation.images.agentview`，状态键 `observation.state`（`eval_checkpoint.py:427-428`，`policy/config.json:12-13`）。图像 84×84×3（`policy/config.json:88-91`），环境侧转为 CHW 且除以 255（`src/dexmg_env.py:356-360`）。`n_obs_steps=1`（`policy/config.json:3`）。本体状态 9 维：`robot0_eef_pos`（3）+ `robot0_eef_quat`（4）+ `robot0_gripper_qpos`（2）（`src/dexmg_env.py:448-452`，`policy/config.json:85-87`）。Square 默认相机在 FPO 包装器里写作 `agentview_image`（`src/dexmg_env.py:391-392`），评估时按检查点映射为 robosuite 相机名 `agentview`（`eval_checkpoint.py:529`，`src/dexmg_env.py:141-142`）。
- **图像预处理链**：`policy.normalize_inputs` 先对 [0,1] 图像做 `MEAN_STD` 归一化（`policy/config.json:4-8` 的 `VISUAL`；`src/flow_model.py:259`），再进入 ViT。`src/flow_net_mlp.py:197-200` 把归一化后的图像乘 255，`src/vit.py:84` 再除 255 并减 0.5。乘除 255 相互抵消，ViT 实际看到的是 MEAN_STD 后再减 0.5 的值。
- **视觉编码器**：ViT，`patch_size=8`，`depth=1`，`embed_dim=128`，`num_heads=4`（`policy/config.json:57,62-65`；结构 `src/vit.py:50-77`）。实际使用 `PatchEmbed2`（`src/vit.py:46` 默认 `embed_style="embed2"`，`:105-131`、`:204-211`：两层卷积，84×84 输出 81 个 patch）。`vit_patch_size=8` 未被动态读入 `PatchEmbed2` 的卷积核。ViT 不能跑 fp64 的源码原因是 `src/vit.py:152` 的 `sdp_kernel(enable_math=False)`。
- **EMA**：检查点 `ema_power=0.995`（`policy/config.json:72`），策略构造 EMA（`src/flow_model.py:107-114`）。评估脚本在 `--load-ema True` 时从 `optimizer.pt` 的 `ema_state_dict` 拷到模型（`eval_checkpoint.py:449-458`）。`model.safetensors` **不含** EMA 权重：27/27 个张量与 `optimizer.pt` 中的 `ema_state_dict` 不同，最大差 **0.338**，`mlp.6.weight` 差 **0.047**（`tasks/M1_review_r1.md` R1-4、`tasks/M1_recheck_r1.md`）。Drive README 写 `model.safetensors` “includes EMA weights”（`downloaded_checkpoints/README.md:27`），与实测不符。EMA 只能从 `optimizer.pt` 读取。本里程碑按评估脚本从 `optimizer.pt` 加载 EMA。
- **速度网络**：MLP 隐层 `[1024,1024,1024]`（`policy/config.json:52-56`），`nn.Sequential` 中 Linear / Mish 交替，最后一层 `mlp.6` 输出 `action_dim * horizon = 112`（`src/flow_net_mlp.py:107-114`）。输出参数化 `flow_network_output_param=u`（`policy/config.json:34`）。
- **时间网格与 zero_sampling**：`linspace(1.0, 0.0, sampling_steps+1)`，从 t=1 积到 t=0（`src/flow_model.py:196-198,287-290`）。`zero_sampling=True` 时初值全零，否则标准正态（`src/flow_model.py:266-269`）。`eval_checkpoint.py` 默认 `zero_sampling=True`（`:66-67`）。
- **Square 回合与奖励**：最大步数 400（`src/dexmg_env.py:115`）。成功定义为 `reward == 1.0` 并立刻 terminate（`src/dexmg_env.py:311-314`）。robosuite 默认稀疏奖励，`reward_shaping=False`（`nut_assembly.py:169-170,253-255`）；成功时奖励为 1。超时由 robosuite `done` 转为 truncated（`src/dexmg_env.py:314`）。
- **评估种子**：`eval_checkpoint.py` 默认 `seed=None`（`:84`）。若提供种子，只设 Python / NumPy / Torch（`:481-487`），不调用环境 seed。FPO 包装器 `seed()` 为空操作（`src/dexmg_env.py:279-283`）。
- **训练数据集**：MH。Drive README 写 Square 使用 `ankile/robomimic-mh-square-image`（`downloaded_checkpoints/README.md:82`）。检查点 `config.json` 不含数据集名字段。BENCHMARKS 同样写 MH（`Docs/response_matched_policy_improvement/BENCHMARKS.md:33`）。

## 5. 未完成、存疑与偏离

1. **EMA 加载**：必须读 `optimizer.pt`。`model.safetensors` 不含 EMA 权重。按安全要求使用 `weights_only=True`。未使用 FPO 默认的无限制 `torch.load`。
2. **`n_action_steps`**：检查点为 8，主评估按派发改为 16。补充 (b) 报告了 8 的结果。
3. **评估包装**：未直接调用 `eval_checkpoint.py` 主函数，原因是 EMA 的 pickle 加载与 `weights_only` 冲突，以及需要 Wilson 区间与逐步日志。环境、策略类、动作选择与图像键映射与原入口一致。主报告口径按派发使用合并的 88/200；FPO 原入口主报告是逐环境均值，见 A2 补注。
4. **EGL**：当前用户不在 `render`/`video` 组，`/dev/dri` 无权限。保持 `MUJOCO_GL=egl`，强制 NVIDIA EGL vendor JSON。详见 `env/INSTALL.md`。
5. **fp32 JVP**：在规定步长集合上 fp32 最佳相对误差略高于 1e-3；fp64 达到约 1e-10。原因是 fp32 中心差分的舍入/截断，不是 JVP 实现错误。ViT 留在 fp32，是因为 `src/vit.py:152` 的 `sdp_kernel(enable_math=False)`。
6. **闭环种子**：原评估默认不播种。一致性测试为满足可重复闭环，在测试内向 `robosuite.make` 传入 seed，未改第三方源码。
7. **得分重放**：M1 无评论家。报告的是 32 轨迹 × 21 决策上的 encode+sample，以及同样规模的全链 JVP。
8. **吞吐窗口**：2010 步测得 1218.80 env-steps/s，12000 步复核为 512.54。r1 估算采用后者。r2 注明：失同步后长程稳态约 270 env-steps/s，512.54 偏高；原估算误读 `data_collection_steps`，也未计入定期评估。M4 预算在 M2 重测。
9. **数据集**：未下载到 `data/`。
10. **30 个缺失纹理**：只补 PNG 资产，未改 robosuite Python。r2 补了可执行恢复命令和 `env/robosuite_textures.sha256`。
11. 基线是否满足 15%–75% 由协调者与用户判断；本文件只报告 88/200 与区间。扣除合并口径约 1.4 个百分点的偏差后仍在门槛内。
12. 未实现任何训练算法，未登录 W&B。
13. 本轮只改文档和锁定文件，未改代码，未重跑评估或测试。
