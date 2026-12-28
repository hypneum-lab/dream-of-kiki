# Research handoff for Dream-of-Kiki agents

Read `STATUS.md`, the latest released heading in `CHANGELOG.md`, and any closer `CLAUDE.md` before proposing a claim-bearing change. This note does not modify the framework spec, axiom set, empirical state, or release version.

## Evidence boundaries to preserve

The 1.5B pilot verdict described in the June correction is invalid because the `mega_v2` fixture leaked training content into evaluation. The related 7B scaling result is contaminated by the same issue. Do not revive either result from cached outputs or from a successful pipeline run. The separate vision/continual-learning ladder and other rows retain their own recorded status.

The cross-machine R1 probe found within-machine checks intact but only partial cross-machine agreement. A bit-exact result on one backend or device is not a cross-device reproducibility claim. The framework's empirical axis remains partial unless a current, status-approved result supports a change.

## Next-agent workflow

- Verify fixture presence and hashes before constructing train/evaluation splits. A missing fixture must fail closed; never replace it with a repeated fallback.
- Keep independent seed pairs and the unit of inference explicit. Separate pipeline validation from evidence for persistent learning or retention after support is removed.
- Treat MLX device, version, dtype, RNG construction and backend as part of the run manifest. Check exact outputs and functional verdicts separately.
- Add or change an axiom only after a spec amendment. Keep results and JSON generated from the recorded run, not hand-edited.

Start with `STATUS.md`, `docs/specs/`, `docs/invariants/`, the relevant milestone record, and the tests nearest the changed substrate. A successful smoke test or port does not resolve an empirical hypothesis.

## Reading NH-03 across delays · 2026-12-28

Use the [original comparison](results/2026-10-25-nh03-ttt.md) for the
initial contrast, the [schedule ablation](results/2026-10-27-nh03-schedule-ablation.md)
for recency and spreading, and the [deferred test](results/2026-10-30-nh03-deferred-eval.md)
for the write-free delay. Keep the evaluated task, order of writes,
delay and substrate with each estimate. The paired seed is the unit
for the schedule comparison. A timing advantage on task 0 does not
settle retention across all previously learned tasks.

## Reading guide · 2026-12-28

```mermaid
flowchart TD
    A["Match the write budget"] --> B["Write early"]
    A --> C["Write late"]
    B --> D["Learn the delay task without writes"]
    C --> E["Learn the delay task without writes"]
```

[Back to the README](../README.md) · [Logo (SVG)](assets/hypneum-logo.svg)
