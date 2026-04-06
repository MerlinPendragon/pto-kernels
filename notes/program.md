# autopto

This is an experiment to have the LLM do its own PTO kernel optimization.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `apr07`). The branch `autopto/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autopto/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `python/pto_kernels/ops/attention` — PTO-DSL based flash atten implementation
4. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
5. **Confirm and go**: Confirm setup looks good.


Once you get confirmation, kick off the experimentation.

## Experimentation

1. Use $remote-bench-910b3 to run benchmark on 910B3.

**What you CAN do:**
- Modify `python/pto_kernels/ops/attention` — these are the only files you edit. 
- Check `notes/optimization_rules.md` for how to optimize PTO.
- Log every round to `notes/perf_log.md`

**What you CANNOT do:**
- Modify `python/pto_kernels/bench`. 
- Modify the evaluation harness. 

**The first run**: Your very first run should always be to establish the baseline, so you will run the baseline setup as is.

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	median_ms	TFLOPS	result	status	description
```

1. git commit hash (short, 7 chars)
2. duration_ns achieved (e.g. 59.160) 
3. TFLOPS achieved (e.g. 9.074897)
4. result OK or not (e.g. OK)
5. status: `keep`, `discard`, or `crash`
6. short text description of what this experiment tried

Example:

```
commit	median_ms	TFLOPS	result	status	description
a1b2c3d	59.160	9.074897	OK	keep	baseline
b2c3d4e	65.160	12.074897	OK	keep	tune QK preload
c3d4e5f	58.260	9.074897	OK	discard	change tileshape 
d4e5f6g	59.160	9.074897	FAIL	crash	change pipeline correctness fail
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autopto/apr07` or `autopto/apr07-npu0`).
s
LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `python/pto_kernels/ops/attention` with an experimental idea.
3. git commit
4. Run the experiment (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results
6. If the grep output is empty, the run crashed. Check the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If median_ms improved (lower), you "advance" the branch, keeping the git commit
9. If median_ms is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous  Ascend PTO expert trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try online searching for Ascend and PTO documentation, try combining previous near-misses, try more radical pipeline changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~5 minutes then you can run approx 12/hour, for a total of about 100 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!
