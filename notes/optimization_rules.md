# Ascend PTO Kernel Optimization Rules (Ultra-Strict)

## Goal
Optimize PTO kernels on Ascend hardware for real, repeatable performance gains while preserving correctness, benchmark fairness, and maintainability.

This document is binding. Codex must follow it in every optimization round.

---

## 0. Primary Principle

PTO kernel optimization is **not** generic code cleanup.
It is a hardware-facing bottleneck removal process.

Every optimization must answer:

1. what is the bottleneck
2. why this change should help on Ascend
3. what metric should improve
4. how correctness is preserved

If these cannot be answered clearly, do not change code yet.

---

## 1. One Hypothesis Per Round

Each optimization round must test exactly **one** hypothesis.

Allowed examples:
- change tile shape only
- reduce one redundant GM->UB movement
- remove one unnecessary barrier/wait
- introduce one double-buffering idea
- reorder one load/compute/store sequence to improve overlap

Forbidden examples:
- change tiling + pipeline + layout together
- change kernel math + scheduling together
- change multiple unrelated helper functions together
- broad “cleanup” mixed with optimization

If one idea requires several edits, all edits must serve the same single hypothesis.

---

## 2. Correctness Before Performance

For every round:

1. modify code
2. run correctness test
3. only if correctness passes, run performance test

Rules:
- no correctness pass -> performance result is invalid
- no “probably correct”
- no benchmark-first workflow
- no tolerance relaxation unless explicitly approved
- no changing reference or workload to make kernel pass

If correctness fails, record failure and stop that round.

---

## 3. Only Touch Kernel Code By Default

Default editable scope:
- `csrc/`
- `kernels/`
- PTO kernel implementation directories
- closely related kernel headers/macros if necessary

Do not modify unless clearly broken:
- benchmark scripts
- run harness
- test logic
- correctness thresholds
- workload shapes
- logging scripts
- perf parser

Never improve numbers by making the benchmark easier.

---

## 4. Mandatory Bottleneck Classification

Before every code edit, Codex must classify the current bottleneck into one of:

- **GMEM traffic bound**
- **UB / tile buffer pressure**
- **small-transfer inefficiency**
- **compute under-utilization**
- **AIC/AIV imbalance**
- **pipeline bubble / poor overlap**
- **barrier / wait / sync overhead**
- **register pressure / occupancy loss**
- **bad tile shape**
- **dependency chain too long**
- **unknown**

If bottleneck is **unknown**, Codex must inspect code and existing profiling evidence first instead of guessing.

---

## 5. Ascend/PTO Mandatory Hardware Checklist

Before each round, Codex must explicitly inspect the following:

### 5.1 Tile shape
Check whether current tile shape causes:
- poor parallelism
- under-filled compute units
- excessive tail/edge overhead
- poor UB usage
- bad vector/cube mapping
- awkward data movement granularity

### 5.2 GM <-> UB movement
Check:
- total movement count
- redundant reloads
- redundant store-back
- partial/tiny copies
- broken contiguity
- poor reuse

### 5.3 Small-packet risk
Check whether current movement pattern creates too many tiny transfers:
- fragmented copy-out
- fragmented copy-in
- per-tile output too small
- repeated metadata-sized transfers
- shape/layout that destroys transfer efficiency

### 5.4 Barrier / wait / set usage
Check:
- number of barriers
- number of waits
- number of set/wait pairs
- whether they serialize stages unnecessarily
- whether producer-consumer ordering is over-constrained

### 5.5 UB pressure
Check:
- tile buffer footprint
- temporary buffer count
- whether larger tiles reduce scheduling flexibility
- whether fusion or buffering is causing pressure explosion

### 5.6 Register pressure
Check:
- too many temporaries
- expanded live ranges
- instruction reordering that increases liveness
- whether optimization may reduce effective occupancy

### 5.7 Pipeline overlap
Check whether load / compute / store overlap is actually improved:
- not theoretical overlap
- not “looks pipelined”
- real reduction of bubbles in steady state

### 5.8 AIC / AIV balance
Check whether kernel is dominated by:
- cube side waiting on vector side
- vector side waiting on movement
- compute units idle because movement or sync dominates
- one pipeline stage over-optimized while another remains the real bottleneck

### 5.9 Dependency structure
Check:
- avoid long dependency chains
- avoid unnecessary serialization
- avoid extra temporaries that extend producer-consumer latency

### 5.10 Bottleneck shift risk
Always ask:
- did this change remove the bottleneck,
- or just move it from GM to UB,
- or from movement to sync,
- or from compute to register pressure?

If likely bottleneck shift is harmful, reject the idea.

---

## 6. Optimization Priority Order

Codex must prioritize optimization ideas in this order:

1. **Eliminate unnecessary data movement**
2. **Fix bad tile shape**
3. **Reduce small-transfer inefficiency**
4. **Improve load/compute/store overlap**
5. **Reduce barrier/wait overhead**
6. **Reduce UB/register pressure**
7. **Improve instruction organization**
8. **Do micro-tuning only after the above**

This means:
- do not start from instruction-level polish if movement is the bottleneck
- do not tweak unroll-like details if tile shape is obviously bad
- do not remove barriers first if the real problem is tiny transfers

---

## 7. Preferred Optimization Directions

Codex should prefer changes like:

- improving tile dimensions for utilization and movement efficiency
- reducing redundant GM load/store
- improving UB reuse
- coalescing or batching small transfers
- improving steady-state pipeline overlap
- simplifying producer-consumer dataflow
- shortening live ranges
- removing provably unnecessary barriers
- reorganizing compute so AIC/AIV are better balanced
- reducing temporary buffers when they do not help overlap

---

## 8. High-Risk Changes Requiring Extra Caution

Codex must treat the following as high-risk:

- larger tiles that may explode UB usage
- fusion that increases live ranges too much
- aggressive buffering that hurts occupancy
- barrier removal without dependency proof
- instruction reordering that changes numerical behavior
- changes that make code much harder to debug for tiny gains
- rewrites based on “maybe faster” with no hardware reason

For high-risk changes, Codex must explain:
- why risk is acceptable
- what failure mode is being watched
- what metric would reveal regression

---

## 9. Forbidden Behaviors

Codex must not:

1. make multiple unrelated changes in one round
2. skip correctness tests
3. claim a win from a single noisy measurement
4. change benchmark workload to improve numbers
5. weaken validation logic
6. do broad rewrites without bottleneck evidence
7. keep random trial-and-error after repeated failure
8. hide failed experiments
9. optimize for code aesthetics instead of hardware bottlenecks
10. declare success based only on theoretical reasoning

---

## 10. Benchmark Discipline

### 10.1 Same workload
Use the same benchmark workload for before/after comparison unless task explicitly changes.

### 10.2 Repeatability
Important performance results must be rerun enough times to judge repeatability.

### 10.3 Noise handling
If data is noisy:
- mark as `inconclusive`
- do not claim improvement
- compare against previous best and local baseline

### 10.4 Win criteria
A round is a valid win only if:
- correctness passes
- benchmark setup is unchanged
- improvement is repeatable
- gain is larger than likely noise
- no obvious regression in maintainability or resource usage that negates benefit

---

## 11. Required Pre-Edit Template

Before editing, Codex must write:

- **Kernel**:
- **Current bottleneck**:
- **Evidence**:
- **Hypothesis**:
- **Why it should help on Ascend**:
- **Expected improved metric**:
- **Main risk**:

If this cannot be filled meaningfully, do not edit yet.

---

## 12. Required Post-Run Template

After each round, Codex must log:

- **Round**:
- **Kernel**:
- **Changed file(s)**:
- **Bottleneck targeted**:
- **Hypothesis**:
- **Change made**:
- **Correctness**: pass / fail
- **Performance**: before -> after
- **Stability**: stable / noisy
- **Confidence**: high / medium / low
- **Resource side effects**:
  - UB pressure:
  - register pressure:
  - sync count:
  - movement pattern:
- **Result**: win / no win / inconclusive
- **Next step**:

---

## 13. Mandatory Logging

Every round must be appended to:

`notes/perf_log.md`

Each entry must contain:
- timestamp
- round number
- kernel name
- changed files
- bottleneck
- hypothesis
- exact change summary
- correctness result
- performance result
- confidence level
- conclusion
- next action

No silent rounds.
No unlogged experiments.

---

## 14. Commit Policy

Commit only when:
- correctness passes
- performance gain is repeatable
- change is meaningfully attributable
- code remains understandable enough to maintain

Commit message format:

`[kernel_name] <optimization_type>: <measured_gain>`

Example:
- `[flash_attn] reduce small GM->UB copies: +7.8%`
- `[rmsnorm] remove redundant barrier: +4.1%`

Do not commit:
- correctness failures
- noisy results
- “maybe faster”
- mixed experimental junk

---

## 15. Three Failed Rounds Rule

If 3 consecutive rounds do not produce a meaningful gain, Codex must stop blind local tweaking and do all of:

1. re-read `notes/perf_log.md`
2. inspect current bottleneck classification again
3. check whether previous rounds attacked symptoms instead of root cause
4. search for a different optimization direction
5. prefer structural changes:
   - tile redesign
   - dataflow redesign
   - movement batching
   - overlap redesign
   - dependency simplification

Do not continue with random micro-edits after 3 failed rounds.

---

## 16. Session Startup Rules

At the start of every optimization session, Codex must:

1. read `notes/optimization_rules.md`
2. read `notes/perf_log.md`
3. understand current best result
4. understand recent failed hypotheses
5. continue from current best known state
6. not restart from scratch blindly

---

## 17. Final Standard

A good PTO optimization is not:
- clever-looking
- complicated
- theoretically elegant

A good PTO optimization is:
- correct
- measurable
- repeatable
- bottleneck-driven
- hardware-justified
- maintainable enough to keep