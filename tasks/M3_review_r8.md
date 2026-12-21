# M3 验收 r8（Claude）

日期：2026-12-21。对象：`tasks/M3_delivery_r6.md`（`tasks/M3_review_r7.md` 第 3 节的两处打回）。

## 1. 结论：通过

P1–P3 全部验收完成，三个脚本可以提交。

## 2. 核对过的内容

- 范围：只改了 `scripts/m3_concurrency.py` 和 `tests/test_m3_concurrency.py`，新增交付文件。没有删除或放宽断言。
- 轮次判断：改为数训练行数。用正式编号构造数据，伴跑完成 1、2、3 个训练轮后被停掉，主测两轮都被采用。
- 退出时刻：等待主测时每 0.2 秒检查一次伴跑，第一次发现退出即记录，之后不再覆盖。
- 测试由 Claude 重跑：选参 13 项、测速 16 项、排队 20 项，全部通过。全程不使用 GPU。

## 3. 没有验证的部分

- `m3_concurrency.py --quick` 和正式 F4 都没有运行，伴跑停止的流程还没有在真实训练上验证。第一阶段跑完后由 Claude 先跑 `--quick`，通过后再把正式命令交给用户。

## 4. 之后的安排

1. 第一阶段 15 个作业跑完后运行 `scripts/m3_select.py --phase 1`，确定 σ，汇报各方法结果。
2. 运行 `--quick`，然后交付 F4 命令，伴跑为 3e-6、种子 101：

```bash
tmux new-session -d -s m3_f4_concurrency "mkdir -p /home/minashiki/RMPI/runs/M3/logs && cd /home/minashiki/RMPI && /home/minashiki/anaconda3/envs/RMPI/bin/python -B /home/minashiki/RMPI/scripts/m3_concurrency.py --companion-lr 3e-6 --companion-seed 101 > /home/minashiki/RMPI/runs/M3/logs/m3_concurrency.log 2>&1"
```

3. 第二阶段选 SFG 学习率。选出的 σ 不是 0.07 时，先用 `scripts/m3_make_dev_configs.py --phase 2 --sigma <σ>` 生成配置。
4. 第 4 个工作进程：排队脚本已通过验收，可以开，但建议不开。4 个作业后期主机内存只剩约 25 GB，且没有交换空间。
