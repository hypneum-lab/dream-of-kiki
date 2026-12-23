# dream-of-kiki — Status

> ⚠️ **CORRECTION 2026-06-19** — the 2026-06-04 **1.5B pilot "Verdict GO"
> (H1 3/3, p≈e-20) is INVALID**: the positive composite is carried entirely by
> `mega_v2`, whose gain is a train/eval **fixture leak** (missing
> `tests/fixtures/mega_v2_sanity.jsonl` → 20-row fallback cycled at n_samples=100
> ⇒ train content = eval content). Leak-free re-run shrinks it ~3× and the
> residual is further inflated by generic SGD warmup; a small replay-specific
> signal (~+0.10 acc over neutral SGD, N=10) survives but is only a *candidate*.
> **The 2026-04-20 7B scaling-law GO is contaminated by the same leak**
> (mega_v2 pre≈0.365 const), so the 1.5B↔7B scaling-law finding is invalid too;
> the 35B never scored mega_v2 and the vision/CL ladder (DR-4 refutation) is
> unaffected. A loader guard now raises instead of silently cycling.
> See `docs/milestones/pilot-cycle3-real-1p5b-CORRECTION-2026-06-19.md`. EC was
> already PARTIAL (no promotion off these pilots), so no DualVer change.

**As of** : 2026-06-04 cycle-3 real 1.5B pilot extended 5 → 20 seeds on real `qwen3p5-1p5b-fp16` weights (`docs/milestones/pilot-cycle3-real-1p5b.{json,md}`, 60 cells, `failed_cells=0`, wall ≈ 6934 s). **Verdict GO — pipeline-validated, sub-powered, 1.5B pilot (NOT the 35B claim)** : H1 rejects H0 3/3 (`p_min` p ≈ 2.4e-20, `p_equ` p ≈ 1.1e-19, `p_max` p ≈ 1.5e-19, n=20) at α=0.0125, gain carried by `mega_v2`. The **E1 powered TOST harness** is delivered (Hedges' g, SESOI g=0.29, α=0.0167 Bonferroni, explicit power analysis) — **≈ 141 pairs needed for 80 % power**, only 20 seeds available (`adequately_powered=False`); honest power deficit recorded, this is **not** a nominal-power proof and `equivalent=False` on all 3 profiles. The **35B bf16 pin is now turnkey** : `qwen3p6-35b-bf16-local` resolves `repo_id` via `os.getenv("KIKI_35B_BF16_PATH", …)` (was a hard-coded nonexistent path) — the real 35B run stays **out of reach of the dev M1 Max (32 GB)** and is ready on the Mac Studio. **hellaswag fixture made real** (200 `rowanz/val` items replace a degenerate 8-item fallback that saturated ≈ 1.0; now ≈ 0.38–0.42, gain isolated to `mega_v2`). **mmlu loader audited — no silent fallback** (raises `ValueError` on missing fixture; the 0.91 is on a real "sanity" subset). No DualVer bump — FC/pilot result, EC stays PARTIAL. Prior : 2026-05-20 11:35 R1 cross-machine probe extended to 3 Apple Silicon variants — M5 (grosmac), M3 Ultra (Studio), M1 Max (macM1, **corrected from initial M1 assumption** via `sysctl machdep.cpu.brand_string`) — at commit `0a8ec29` post-B5. Within-machine R1 9/9 intact on all 3 ; functional verdict identical (816/816 pytest pass, 87.70% coverage, mypy + ruff clean everywhere). **Cross-machine R1 PARTIAL FAILURE** : 2/5 entries match across all 3 (downscale, restructure — RNG-free), 3/5 diverge in a **non-monotone** pattern : `replay` and `full_pipeline` cluster M3 Ultra == M1 Max ≠ M5, `recombine` clusters M5 == M3 Ultra ≠ M1 Max. An MLX primitive probe localises the M1 Max-specific divergence to **`mx.random.normal(shape, key=mx.random.key(seed))` with a directly-constructed key** : the same call with a `mx.random.split`-derived key matches all 3 ; `mx.random.uniform`, `mx.random.split`, and `mx.random.key` themselves match. Filed upstream as [ml-explore/mlx#3568](https://github.com/ml-explore/mlx/issues/3568) ; followups tracked in [#25](https://github.com/hypneum-lab/dream-of-kiki/issues/25). **The prior 2026-05-04 claim of "Studio M3 Ultra ↔ macM1 M1 Max bit-exact" PARTIALLY regresses post-B4/B5** — 4/5 R1 entries still match on that pair, but `test_r1_recombine` (added in B4) now diverges. No FC/EC bump (within-machine contract intact). Full report : `docs/milestones/r1-cross-machine-m5-vs-m1-2026-05-20.md` + JSON sibling. Approach-B sub-projects B0-B5 of issue #15 all delivered on `main` (latest `cef2aac` plus PR #23 paper1-fr mirror → origin `0a8ec29`) ; 4-of-4 dream ops emit real channel outputs + `apply_channel_outputs` closes the awake/dream loop (`C-v0.20.0+PARTIAL`, package `0.18.0`). No FC bump from this R1 probe (within-machine contract intact). Prior : 2026-05-04 17:30 G6 family convergent-validation matrix CLOSED with 2/4 cells filled at user-requested compute reallocation : (a) Helium-2B + real MMLU = H9-B null (Welch p=0.4963 g=0.0054, 20/20 included), (b) Helium-2B + symbolic CL = INSUFFICIENT (19/20 excluded, Helium too small for bit-string rules at rank=8 / 50 iters), (c) Path A* Studio Qwen-35B + MMLU **ABANDONED** at ~30/100 partials per §9.3 amendment (compute reallocated to other projects), (d) Path C Studio Qwen-35B + symbolic CL **NEVER LAUNCHED** (queued behind A* which was abandoned). H10-D / H11-D conjunctions UNRESOLVED. Provisional read : the framework C 4-channel coupling shows NO positive empirical claim across any pre-registered scope ceiling tested across the entire programme (G4-quater H4-C empty, G4-quinto H5-C empty, G4-sexto H6-A empty + N=95 confirmatory, G4-septimo H6-B empty + H6-C universality confirmed, G6 Path A INSUFFICIENT, Path D Step 1 H9-B null, Path D Step 2 INSUFFICIENT, Path A* + Path C deferred). The Helium-tier null is the only confirmed real-LLM-tier finding ; Qwen-tier verdicts deferred indefinitely. Driver fixes shipped : --subdomains CLI, derive_pilot_label namespacing, scripts/setup_m1max_helium_path_d.sh, fork import + Metal cache + base-path fixes. Prior : G6 family convergent-validation matrix at midpoint (1/4 cells filled with null verdict, 1/4 with INSUFFICIENT methodological finding, 2/4 pending) : (a) **Path D Step 1 DONE** (Helium-2B + MMLU, 4410s wall, 20/20 cells included, Welch p=0.4963 g=0.0054 → **H9-B null** real-LLM wash-out at dense-2B tier on knowledge-recall benchmark), (b) **Path D Step 2 DONE** (Helium-2B + symbolic CL, 4803s wall, 19/20 excluded by underperforming-baseline rule → **INSUFFICIENT**, Helium-2B at LoRA rank=8/50 iters lacks capacity to acquire bit-string rules), (c) **Path A* in flight on Studio** (PID 80542, ~2h elapsed of ~5h, ~30/100 partials, Qwen-35B + MMLU), (d) **Path C scaffolded but NOT launched** (Qwen-35B + symbolic CL queued after A*). Combined Path D : H11-A_MMLU=H9-B null, H11-A_synth=INSUFFICIENT, H11-D `unresolved`. Convergent validation now depends on Qwen-35B paths. Empirical pattern across the program : NO positive empirical claim of the framework C 4-channel coupling has fired across any pre-registered scope ceiling tested (G4-quater H4-C empty, G4-quinto H5-C empty, G4-sexto H6-A empty, G4-septimo H6-B empty, H6-C universality confirmed, G6 Path A INSUFFICIENT, Path D Step 1 H9-B null). Driver fixes shipped : --subdomains CLI flag, derive_pilot_label for partial-dump namespacing, scripts/setup_m1max_helium_path_d.sh reproducible bootstrap. Prior : G6 family convergent-validation program in flight : (a) **Path A* in flight on Studio** (PID 80542 launched 12:33, real MMLU 50/50 on Qwen-35B-A3B-MoE, ~7 min/partial bottleneck = mlx_lm.generate sequential eval, ETA ~10h), (b) **Path D Step 1 in flight on M1 Max** (PID 69245 launched 13:01, Kyutai Helium-1 2B dense substrate from `kyutai/helium-1-2b` HF cache, real MMLU 50/50, peak mem 4.66 GB / 64 GB budget, ~7.75 min/partial, ETA ~12h), (c) **Path C symbolic CL scaffolded** (pre-reg `a35437a`, fixture `tests/fixtures/symbolic_cl_g6.jsonl` 500 records 5 bit-string transformations, NOT launched), (d) **Path D Step 2 symbolic CL queued** after Step 1 finishes. Convergent-validation principle locked in pre-regs : H10-D `confirmed_positive_universal` (all 4 cells of {H9_MMLU, H10_synth, H11_helium_MMLU, H11_helium_synth} matrix consistently positive) is the only path to a confirmatory framework C real-LLM tier claim ; resolution states `scale_locked_positive` / `family_locked_positive` / `benchmark_locked` / `divergent` reported as positive scientific findings, NOT aggregated. G4-octavo ViT-tiny pilot (pre-reg `698af7d`) ABANDONED before milestone commit per §9.2 amendment (~4.5 min/cell on Studio attention without flash-attn). G6-Studio Path A INSUFFICIENT (commit `d963b24`, 19/20 excluded on synthetic 10/10) — pipeline integrity verified end-to-end at real-LLM scale, fork import + Metal cache + base-path fixes shipped. Prior : G6-Studio Path A real-LoRA pilot completed end-to-end on Mac Studio M3 Ultra (20 cells × 5 subdomains = 100 measurements, ~52 min wall, peak Metal mem 139 GB) — first real-LLM-scale dreamOfkiki run, fixes G6 Path B spectator caveat by mutating live LoRA delta tensors via KIKI-Mac_tunner mlx_lm fork ; **verdict INSUFFICIENT** (19/20 cells excluded by underperforming-baseline rule on 10-train/10-eval synthetic fixture, h9a=h9c=INSUFFICIENT, NaN test statistics) ; pipeline integrity verified (35B bf16 + LoRA convergence loss 0.74→0.07 + 4-channel dream coupling on live delta + MMLU letter-argmax eval) ; G6-Studio Path A* follow-up queued with production MMLU shards (200/subject) ; CNN-tier scope ceiling (G4-septimo H6-C) unaffected ; production-blocker fixes shipped (fork import + Metal cache + itemlen text pre-format + base-path correction + PYTHONPATH=/tmp fork activation) ; EC stays PARTIAL, FC stays C-v0.12.0. Prior : G4-septimo Tiny-ImageNet H6-C UNIVERSALITY CONFIRMED (240 cells N=30 Studio M3 Ultra ~3h11 wall, 54-58 s/cell) — H6-B confirmed (Welch p=0.9247, g=-0.0246, mean_mog=0.3864 vs mean_none=0.3891 on Split-Tiny-ImageNet G4MediumCNN), conjunction `H6-A AND H6-B` resolves to **CONFIRMED**, RECOMBINE-empty universality flag now spans full pre-registered scope {Split-FMNIST, Split-CIFAR-10, Split-CIFAR-100, Split-Tiny-ImageNet} × {3-layer MLP, 5-layer MLP, small CNN, medium CNN} ; DR-4 evidence v0.6 amended : DR-4 prediction "richer ops yield richer consolidation" empirically refuted across entire escalation ladder ; STABLE promotion blocked at this scope ceiling, transformer/hierarchical-E-SNN/ImageNet-1k/real-LLM remain open ; EC stays PARTIAL, FC stays C-v0.12.0. Prior : G4-sexto Step 1 CIFAR-100 100-class pilot (N=30 Option B, 240 cells, 80 min M1 Max) — **H6-A confirmed** (Welch p=0.8450, g=0.057, mean_mog=0.3622 vs mean_none=0.3580 on Split-CIFAR-100 G4SmallCNN), H6-B deferred (Tiny-IN locked under Option B → G4-septimo), H6-C universality conjunction deferred ; DR-4 evidence v0.5 amended : empirical-emptiness scope extended from {FMNIST, CIFAR-10} to {FMNIST, CIFAR-10, CIFAR-100} × {3-layer MLP, 5-layer MLP, small CNN}, robust to 10× class-budget scaling ; EC stays PARTIAL, FC stays C-v0.12.0 ; confirmatory N=95 Studio re-confirmed H6-A (760 cells, 76 effective per arm, mog=0.3701 vs none=0.3592, g=0.153, Welch p=0.3457, fail-to-reject at α=0.0167, empirical-emptiness claim survives precision increase). Prior : Studio CPU exploratory pilots (3 small pilots in parallel with G4-sexto Studio N=95 GPU run, ~6 min total wall) — (1) **K2 real-substrate** validation on 24 modules sampled from SpikingKiki-V4 35B-A3B (31 070 modules, LIF metadata applied), 276 pairwise MVL : mean=0.3855 inside K2 invariant band [0.27, 0.39] (eLife 2025 BF=58 SO-spindle anchor), 45.7% pairs strictly within → *partial empirical support* on real substrate ; (2) **R1 cross-machine verification** : `tests/reproducibility/` 9/9 PASS on Studio Python 3.14.4/MLX 0.31.1 with hashes identical to M1 Max Python 3.12 baseline → cross-machine bit-exact match observed on Apple Silicon pair, but `golden_hashes.json` entries remain flagged `pending_review` (the previously claimed promotion to `validated_cross_machine_2026-05-04` was a STATUS narrative that never propagated into the JSON ; corrected 2026-05-10) ; (3) **Robertson 2018 sequential-ordering test** : 6 perms × 5 seeds = 30 cells, max pairwise Hedges' g vs canonical = 0.079 → H_RO-A (permutation effect SMALL, |g| < 0.2), descriptive support for DR-3 intra-cycle ordering corollary. All exploratory, no FC/EC bump. Prior : G5-ter (H8-C partial, CNN closes ~2/3 cross-substrate gap), G5-bis (H7-B MLX-only artefact for LIF MLP), G4-quinto (H5-C CONFIRMED, RECOMBINE-empty universalises FMNIST+CIFAR-CNN), G4-quater (H4-C CONFIRMED on FMNIST 3-layer).
**Version** : C-v0.25.0+PARTIAL (package `0.25.0` in `pyproject.toml`
and `CITATION.cff` ; source of truth = latest released heading of
`CHANGELOG.md`, see README → *Versioning*)
**Phase** : Paper 1 v0.2 PLOS CB submission preparation. Cycle-3
Phase 1 1.5B sanity GO 3/3 (commit `22c58c9`, 46.75 min Studio) ;
Phase 2 multi-scale (7B + 35B) + Norse cross-substrate + fMRI
pilot **deferred to Paper 2** per
`docs/milestones/cycle3-plan-adaptation-2026-04-20.md` adaptation
matrix.

Active gate : **Paper 1 v0.2 PLOS CB submission preparation**
(arXiv prep + DR-2 external review + PLOS CB cover letter).

Public repo : https://github.com/electron-rare/dream-of-kiki
Public org repo : https://github.com/hypneum-lab/dream-of-kiki

---

## Program progress

Cycle 1 calendar : 28 weeks total (S1-S28) — closed at C-v0.5.0+STABLE
Cycle 2 calendar : all 5 phases delivered (Phase 1 E-SNN substrate,
Phase 2 P_max wiring, Phase 3 cross-substrate ablation, Phase 4
Paper 2 narrative, Phase 5 async worker + closeout) ;
G9 = FULL-GO/STABLE
Cycle 3 calendar : 6 weeks (S47-S52) — **adapted 2026-04-20 for
PLOS CB pivot**. Phase 1 sem 1-3 DONE (loaders + Qwen MLX wrappers
+ real ops + scaling law + Bonferroni + 1080-runner + 1.5B sanity
GO 3/3 + DualVer +PARTIAL). Phase 2 sem 4-5 infra DONE (Norse
wrapper + SNN ops + Studyforrest BOLD + HMM + CCA). Multi-scale
empirical (7B + 35B), Gate D, Norse cross-substrate pilot, fMRI
pilot, Paper 1 v2 narrative : **all deferred to Paper 2**. Paper 1
v0.2 retargeted PLOS Computational Biology (commit `d6866f3`),
draft rendered (`docs/papers/paper1/build/full-draft.pdf`,
22 pages). Active gate : **Paper 1 v0.2 PLOS CB submission
preparation** (G10 cycle-3 Gate D folded into Paper 2 backlog).

## Test suite

See the [Actions tab](../../actions) for the live count and
coverage. Last audited snapshot (2026-05-10, macOS Apple Silicon,
commit `0a8ec29`): 708 total, 693 passing, 12 xfailed (DR-2
falsified perms), 0 failing; coverage 91.31% line. The default
gate is `--cov-fail-under=40` (`pyproject.toml`); the Linux CI
(`ci.yml`) relaxes it to 30% (MLX tests excluded on Linux); the
macOS nightly (`r1-nightly.yml`) runs `tests/reproducibility/`
with `--no-cov`, without a coverage gate.

Note: bare test counts in prose (e.g. "914 tests") are intentionally
removed from STATUS.md to avoid stale doc-truth drift (#66); see
Actions for the current number.

R1 output-hash API landed (`register_output_hash` /
`get_output_hash` on `RunRegistry` ; sibling table
`run_output_hashes`). The `test_r1_registry_output_hash_contract`
contract test is no longer `xfail` — second half of R1 is now
caller-enforceable. Multi-artifact support landed (issue #2) :
schema keyed on `(run_id, artifact_name)`, idempotent migration
from the v1 single-hash layout, plus `list_output_hashes(run_id)`.

R1 reproducibility status (audited 2026-05-10, rebaselined
2026-05-10 N2 Task 3): all 5 entries in
`tests/reproducibility/golden_hashes.json` remain
`"status": "pending_review"`. The previously-claimed promotion to
`validated_cross_machine_2026-05-04` was a STATUS narrative that
never propagated into the JSON — corrected. Triage of the
post-Task 2 dirty diff confirmed deterministic drift (consecutive
runs stable; only the `commit` metadata field updates), traced
to runtime-environment evolution (mlx / native wheels) rather
than any source or `uv.lock` change in this repo. 3 hash values
were rebaselined (`test_r1_full_pipeline`, `test_r1_recombine`,
`test_r1_replay`); 2 entries refreshed `commit` metadata only
(`test_r1_downscale`, `test_r1_restructure`). See
`tests/reproducibility/REBASELINE_NOTE.md` for the per-entry
old → new diff, the verification recipe, and the follow-up
hardening plan (tighter `mlx` / `numpy` pinning before any
promotion to `accepted`). Cross-machine validation remains
pending.

**2026-04-21 DualVer bump (FC-PATCH)**: DR-2 weakened with precondition excluding RESTRUCTURE-before-REPLAY permutations. See CHANGELOG `[C-v0.7.1+PARTIAL]` and amendment doc.

## DualVer status

| Axis | Value | Meaning |
|------|-------|---------|
| FC   | v0.25.0 | Latest : C-v0.25.0 (Wave 3b M7 diffusion substrate DR-3 conformance, Track S). Intervening bumps v0.13.0–v0.24.0 (Wave 3b B0–B6c + M1–M3) are recorded per-entry in `CHANGELOG.md` — not re-listed here. Earlier history : v0.12.0 (Wake-Sleep CL ablation baseline, 2026-05-03), v0.11.0 (K2 phase-coupling invariant, 2026-05-02), v0.7.0–v0.10.0 (cycle-3 launch, DR-2 weakening, axioms API, micro-kiki LoRA substrate + recombine handler). |
| EC   | PARTIAL | Cycle-3 Phase 1 sem 1-3 DONE (loaders + wrappers + real ops + scaling law + Bonferroni + 1080-runner + 1.5B sanity GO 3/3 + DualVer +PARTIAL bump). Cycle-3 Phase 2 sem 4-5 infra DONE (Norse wrapper + SNN ops + Studyforrest BOLD + HMM + CCA). Multi-scale empirical 7B + 35B, Gate D verdict, Norse cross-substrate pilot, fMRI pilot : deferred to Paper 2 per PLOS CB pivot 2026-04-20 (`docs/milestones/cycle3-plan-adaptation-2026-04-20.md`). 2026-06-04 real 1.5B pilot GO is **pipeline-validated, sub-powered** (20 seeds vs ≈ 141 required) → **no EC promotion**, stays PARTIAL. STABLE → PARTIAL per framework-C §12.3 transition rule |

Next target : C-v0.25.0+STABLE deferred to Paper 2 closeout (Phase 2 multi-scale cells re-closed). Paper 1 v0.2 PLOS CB submission does **not** trigger STABLE promotion (scope reframing only).

## Gates

| Gate | Target week | Status |
|------|-------------|--------|
| G1 — T-Col fallback lock | S2 | ✅ LOCKED Branch A Studyforrest |
| G2 — P_min viable | S8 | ⏳ Pending S5-S8 |
| G3 — DR-2 proof peer-reviewed | S8 | ⏳ Draft S6 + review S6-S8 |
| G3-draft — DR-2 proof circulated | S6 | ⏳ Pending |
| G4 — P_equ fonctionnel | S12 | 🔶 G4-quinto PARTIAL (2026-05-03 — H5-A False, H5-B False, H5-C **CONFIRMED** (Welch fail-to-reject mog vs none on CNN, p=0.9918 g=-0.0026 N=30) ; RECOMBINE-empty universalises across 2 benchmarks × 2 substrates ; DR-4 partial refutation **universalises** across FMNIST + CIFAR-CNN ; EC stays PARTIAL per pre-reg §6 ; FC stays C-v0.12.0 ; promotion to STABLE blocked pending ImageNet / transformer / hierarchical E-SNN follow-up. Prior : G4-quater 2026-05-03 PARTIAL — H4-A False, H4-B False, H4-C **CONFIRMED** (FMNIST 3-layer Welch p=0.989 g=0.002 N=95)). |
| G5 — PUBLICATION-READY | S18 | ⏳ Pending |
| G6 — Cycle 2 decision | S28 | ⏳ Pending |
| G7 — E-SNN substrate conformance | cycle-2 Phase 1 | ✅ LOCKED |
| G8 — P_max profile wired | cycle-2 Phase 2 | ✅ LOCKED |
| G9 — cycle-2 publication-ready | cycle-2 closeout | ✅ FULL-GO/STABLE |
| G10 — cycle-3 Gate D (H1-H6) | cycle-3 sem 3 | ⏸ DEFERRED to Paper 2 (PLOS CB pivot 2026-04-20 — only 1.5B cell available, multi-scale 7B+35B + Gate D moved to Paper 2 backlog) |
| Paper 1 v0.2 PLOS CB | 2026-04-20 → submission | ▶ ACTIVE (draft rendered `docs/papers/paper1/build/full-draft.pdf` 22 pages 296 KB ; arXiv prep + DR-2 external review + cover letter pending) |
| G6 — micro-kiki real LLM CL stream | 2026-05-03 → milestone | 🔶 PARTIAL (Path B inference-only, M1 Max ; pre-reg amended for G4-bis g_h1=-2.31 ; spectator pattern observed across 4 arms ; H_NEW reformulated as exploratory infrastructure validation per `docs/osf-prereg-g6-pilot.md` §0 + §2 ; Path A Studio = future work, blocking STABLE promotion per pre-reg §6) |
| G5-pilot — cross-substrate DR-3 empirical | 2026-05-03 → milestone | 🔶 PARTIAL (E-SNN thalamocortical, numpy LIF, 20 cells, 4 min M1 Max ; within-substrate spectator pattern reproduces G4-bis (P_min ≡ P_equ ≡ P_max retention 0.5119) ; cross-substrate Welch vs MLX rejects H0 at α/4=0.0125 (baseline g=9.98, dream arms g=3.49) ; absolute retention diverges, qualitative spectator pattern matches ; no DR-3 evidence upgrade at absolute level ; G5-bis with G4-ter richer head = future work) |
| G5-bis — richer head cross-substrate | 2026-05-03 → milestone | 🔶 PARTIAL (E-SNN richer LIF, 40 cells Option B, ~16 min M1 Max ; own-substrate g_h7a=0.1043 fail-to-reject Welch p=0.4052 below H7B threshold 0.5 ; cross-substrate aggregate vs G4-ter MLX richer head all 4 arms reject H0 at α/4=0.0125 (baseline g=3.23, dream arms g=4.02, P_min g=4.20) ; **classification H7-B = MLX-only artefact**, G4-ter +2.77 effect does NOT transfer to E-SNN ; DR-3 evidence revised : axiom-test-level guarantee preserved, empirical effect-size transferability refuted at this N ; confirmatory N=30 Option A + spiking-CNN G5-ter + ImageNet escalation = future work) |
| G5-ter — spiking-CNN cross-substrate H8 | 2026-05-03 → milestone | 🔶 PARTIAL (E-SNN spiking-CNN 4 layers Conv-LIF + Conv-LIF + avg-pool + FC-LIF + Linear, STE backward, pure-numpy Conv2d ; 40 cells Option B, 36 min M1 Max, train shard subsampled to 1500/task per documented amendment D-1 ; own-substrate g_h8=-0.1093 fail-to-reject Welch p=0.5992 below H7B threshold 0.5 ; cross-substrate aggregate vs G4-quinto Step 2 MLX small-CNN all 4 arms reject H0 at α/4=0.0125 (g_mlx_minus_esnn ∈ [+1.21, +1.32], g_p_equ_cross=+1.31 between H8-A floor 2.0 and H8-B ceiling 1.0) ; **classification H8-C = partial**, architecture closes ~2/3 of G5-bis cross-substrate level gap (+4.02 → +1.31 at P_equ) but cycle-3 positive effect remains absent on E-SNN regardless of architecture ; DR-3 evidence revised : empirical effect-size transferability now refuted at two architectural depths ; confirmatory N=30 Option A = future work — see `docs/milestones/g5-ter-aggregate-2026-05-03.md`) |

## Critical risks watched

| ID | Risk | Status |
|----|------|--------|
| R-EXT-01 | fMRI lab outreach fail | **MITIGATED** via Branch A Studyforrest |
| R-CHA-01 | Cognitive overload > 15h/sem | Monitoring Dream-sync Monday |
| R-FRM-01 | DR-2 proof fails | Fallback DR-2' canonical order ready |
| R-IMP-01 | Swap guards too strict | Configurable thresholds, permissive start |
| R-CAL-01 | Paper 1 reject | Fallback PLoS CB / Cognitive Science |

## Outstanding human actions

1. **OSF upload + Amendment #1** — DONE. Primary DataCite DOI
   `10.17605/OSF.IO/Q6JYN` auto-registered 2026-04-19T00:28:05Z.
   Amendment #1 (Bonferroni family restructure for cycle-3)
   filed 2026-04-21 as Open-Ended Registration at DOI
   `10.17605/OSF.IO/TPM5S` (https://osf.io/tpm5s/), linked to
   parent Q6JYN. Paper 2 H1-H4 confirmatory status unlocked for
   S5+ runs. Both registrations accessible via the project page
   https://osf.io/q6jyn.
2. **Emails T-Col fMRI labs** — Huth, Norman, Gallant outreach
   using `ops/formal-reviewer-email-template.md` adapted.
3. **Formal reviewer recruitment** — Q_CR.1 b, 3 candidates from
   academic network for DR-2 proof review (S3-S5 target).

## Open science artifacts (planned)

- [x] Repo public GitHub `electron-rare/dream-of-kiki`
- [x] OSF project + pre-registration DOI `10.17605/OSF.IO/Q6JYN` (DataCite-minted 2026-04-19T00:28:05Z on OSF publish)
- [ ] HuggingFace models `clemsail/kiki-oniric-{P_min,P_equ,P_max}` (S22)
- [ ] Zenodo DOI for harness (S22)
- [ ] Zenodo DOI for models (S22)
- [ ] Public dashboard `dream.saillant.cc` (S13+)

## License

- Code : MIT
- Docs : CC-BY-4.0
- Authorship byline (Paper 1) : dreamOfkiki project contributors
