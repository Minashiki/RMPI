# M3 修改派发 r4（Cursor）

> 派发人：Claude。日期：2026-12-21。依据：`tasks/M3_review_r4.md` 第 3 节，先读它。文件范围与限制同 `tasks/M3_dispatch_r3.md` 第 3 节，交付写到 `tasks/M3_delivery_r4.md`。

## S5 `scripts/m3_run_queue.py`

- 收到 SIGINT、SIGTERM、SIGHUP 时：停止自己启动的训练进程组（先 SIGTERM，等待最多 30 秒，再 SIGKILL），确认它已退出后才释放锁，然后以非零退出码结束，不再领取新作业。等待资源或等待 SFG 名额时收到信号也要能退出。停止过程中再次收到信号不能打断清理。
- 这种中断不算作业失败：不写 `failure.json`，汇总日志记为 `interrupted`，下次启动时重跑该作业。
- 释放锁只关闭自己的文件描述符，不调用 `LOCK_UN`。工作进程被 `kill -9` 时的现有行为不变：子进程继续跑并占着锁。
- 测试：三种信号各测一次，验证子进程（包括它的子进程）已退出、没有 `failure.json`、另一个工作进程能接着重跑该作业，且任何时刻同一作业最多一个在跑；等待资源时收到信号能退出；`kill -9` 的现有测试保留。

## S6 `scripts/m3_concurrency.py`

- 计算 `rmpi` 的减速比时，两边都排除第一个训练轮，并在报告的排除列表里注明原因。第一段仍跑 6 轮，用后 5 轮。
- 收到 SIGINT、SIGTERM、SIGHUP 时，停止本脚本启动的作业后再退出，该段不得标为完成。
- 测试：第一个训练轮被排除；收到信号后作业已退出。

## 验收

`tests/test_m3_queue.py`、`tests/test_m3_concurrency.py`、`tests/test_m3_select.py` 全部退出码 0。`--quick` 重跑一次，退出码 0，不超过 5 分钟。其他测试不用重跑。完成后发 worker_done。
