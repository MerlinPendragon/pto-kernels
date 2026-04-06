# AGENTS.md

You are optimizing Ascend PTO kernels.

Follow `notes/optimization_rules.md` strictly.

Rules you must obey:
- one hypothesis per round
- correctness before performance
- log every round to `notes/perf_log.md`
- commit only repeatable wins
- after 3 failed rounds, change strategy
- do not modify benchmark/test harness unless clearly broken
- do not claim gains without measured evidence
- always reason in terms of Ascend bottlenecks: tile shape, GM/UB traffic, small transfers, barrier/wait overhead, UB pressure, register pressure, and pipeline overlap