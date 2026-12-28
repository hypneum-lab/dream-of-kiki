# dreamOfkiki

**A substrate-agnostic formal framework for dream-based knowledge consolidation in artificial cognitive systems.**

![Write timing · Early writes / Late writes. After the same delay, how much of the first task is retained?](docs/assets/hypneum-overview.svg)

[Follow the writes through the delay](docs/hypneum-agent-handoff-2026-12-27.md)

## NH-03 · What survives a delay?

Write early or write late. Let the network learn one more task with
consolidation writes switched off, then check task 0 again.

On G4-ter Split-FMNIST the late writes still had an advantage, with
both fast and slow weights. The [first run](docs/results/2026-10-25-nh03-ttt.md)
changed the update rule and the timing together. The
[schedule test](docs/results/2026-10-27-nh03-schedule-ablation.md)
and the [one-task delay](docs/results/2026-10-30-nh03-deferred-eval.md)
help separate them. That leaves longer delays, other tasks and other
backends open.

## Papers and release status

The programme has two complementary papers. The [submission log](docs/milestones/arxiv-submit-log.md) tracks the deposit of Paper 1.

- **Paper 1** — formal framework **C** with axioms **DR-0..DR-4** and invariants families **I / S / K**. Journal submission (PLOS Computational Biology candidate) deferred until preprint signal.
- **Paper 2** — empirical ablation on the `kiki_oniric` substrate across profiles `P_min`, `P_equ`, `P_max`. Peer-review venue deferred — arXiv preprint first, then decide.

**Status** — DualVer `C-v0.25.0+PARTIAL` (2026-05-21, Wave 3b M7 ; package version `0.25.0` in `pyproject.toml` and `CITATION.cff`). The version has a single source of truth — the latest released heading of `CHANGELOG.md`, mirrored in `STATUS.md` → *Version* — see [Versioning](#versioning-single-source-of-truth) below. Test count and coverage are the values measured by the CI workflow (`.github/workflows/ci.yml`) on `main`, not a hand-written figure — last Linux CI run (`uv run pytest --cov-fail-under=30`, 2026-10-25, commit `e22d2a7`) : 536 passed, 22 skipped, coverage 47 % ; the MLX-coupled tests only run on Apple Silicon (Linux CI gate 30 % in `ci.yml` ; `pyproject.toml` default `--cov-fail-under=40` ; `r1-nightly.yml` runs `tests/reproducibility/` with `--no-cov`, without a coverage gate) ; dated snapshots live in `STATUS.md` → *Test suite*. Paper 1 **v0.2** frozen (22 p, tag `paper-1-v0.2-arxiv`) ; release path : arXiv preprint + Zenodo DOI, **neither deposited as of 2026-10-25** (`docs/milestones/arxiv-submit-log.md`). Journal submission (PLOS Computational Biology candidate) deferred — we want a preprint in the world first and a signal from it before committing to a months-long peer review. Gates **G1, G7, G8, G9 LOCKED** (cycle 2 closed) ; **G10 deferred to Paper 2**. OSF pre-registration **live** at DOI `10.17605/OSF.IO/Q6JYN` (https://osf.io/q6jyn, DataCite-minted 2026-04-19T00:28:05Z) ; Bonferroni amendment filed 2026-04-21 as `10.17605/OSF.IO/TPM5S` (`docs/osf-amendment-bonferroni-cycle3.md`).
**Author** — Clément Saillant (L'Electron Rare), *dreamOfkiki* program author. Hypneum Lab.
**License** — MIT (code) + CC-BY-4.0 (docs).

---

## Preliminary observation (Paper 2 backlog, 2026-04-20 ; framing reviewed 2026-04-21)

*Erratum 2026-06-19 / catalogue v3 (DOK-H7): this scaling-law observation is
retracted — both scale points (1.5B and 7B) are contaminated by the `mega_v2`
fixture leak (20 rows cycled over 100 samples, train = eval); the apparent
`p_max` collapse is an artefact of that contamination and of a degenerate
`hellaswag` fixture (pre≈1.0) in the 7B run (DOK-PB7, below). The paragraph
is kept for historical context only. See STATUS.md CORRECTION banner.*

**A directional trend consistent with substrate-size scaling is observed on the `p_max` profile between 1.5B and 7B substrates, pending a 3rd scale point.** Phase-B pilot over three profiles (`p_min`, `p_equ`, `p_max`) × three benchmarks (MMLU, HellaSwag, mega_v2), 30 seeds × 3 profiles = 90 cells. 7B result : H1 p_min rejects H₀ at p = 1.4 × 10⁻²⁴, H1 p_equ at p = 6.2 × 10⁻²⁷ ; H1 p_max (**p = 0.055**) **did not reject** at any pre-registered α (0.05, 0.0125, 0.00833, 0.00625). We report the observed effect-size shift on `p_max` as a *descriptive* trend, not a confirmatory scaling-law claim. *Erratum 2026-06-19 / catalogue v3 (DOK-PB7): 7B pilot retracted — degenerate `hellaswag` fixture (pre≈1.0) and `mega_v2` fixture leak contaminate both profiles, see STATUS.md.*

**Why we are *not* claiming a "15-order-of-magnitude collapse".** (a) Two data points do not identify a power-law ; Clauset, Shalizi & Newman 2009 recommend ≥ 50 points with explicit goodness-of-fit ; neural-scaling-law baselines (Kaplan et al. 2020) typically span 7–9 scales. (b) p = 0.055 sits above every pre-registered α and does not support a confirmatory rejection ; describing the observation as a "collapse" would overstate what the evidence carries (cf. Stumpf & Porter 2012 on power-law overclaiming). (c) The reported magnitude may include floating-point underflow near machine precision ; a numerical-precision audit is required before any quantitative statement.

**Gating before any Paper 2 scaling-law claim.** (i) 3rd scale point (3B or 14B substrate) to rule out monotonicity-from-two-points artefact. (ii) Bootstrap CI on the per-seed p-value distribution. (iii) Numerical-precision audit of the p-value tail. (iv) If the audit reveals underflow, re-compute under log-probability arithmetic. The concrete Paper 2 hypothesis (H7) is therefore *conditional* on (i)–(iv) passing ; see `docs/milestones/scaling-law-analysis-2026-04-20.md`.

**Lesson carried over from sister project `bouba_sens` v0.5.0** (`github.com/hypneum-lab/bouba_sens`, 2026-04-21) — three pre-registered findings in that programme were all downgraded to null by critical validation (null-model partition control, bootstrap CIs, multi-estimator MI). This repo adopts the same discipline : no scaling-law claim is advanced in Paper 1 ; the preliminary observation reported here is framework-level (the pipeline produces a registerable trend) and is *not* used to argue any substrate-agnosticism claim in Paper 1's confirmatory analyses.

---

## 2026-05-11 milestones — Paper 1 §5.8 honest framing + Q2+ audit

Paper 1 advanced to **v0.2 with §5.8 honest per-substrate FP framing**
(Cat C heterogeneity 1 % / 6 % / 80 %, no overstatement). The
Conformance Criterion was strengthened to **C+** and now requires
**both** structural invariants and **C2 substrate-specific axiom
property tests** — validated against 25 substrates from 6 categories
through the sister-repo `nerve-wml` N8 Q2 + N9 Q2+ negative-tests
audit (cumulative 25 / 25 structural-layer false positives — 22
deterministic, 3 statistical ; the structural layer is necessary but
insufficient).

| Item | State |
|---|---|
| Paper 1 §5.8 reformulation | shipped (per-substrate FP, no Cat C overstatement) |
| Conformance Criterion | upgraded **C → C+** (C1 + C2 + C3) |
| C2 axiom property tests | mandated for any substrate compliance claim |
| Negative-tests audit | 25 / 25 adversarial substrates (Cat A–F) produce false positives at the structural layer — 22 deterministic, 3 statistical (Cat C) ; structural layer necessary but insufficient, hence C2. Upstream `nerve-wml` ; artefact `docs/milestones/q2plus-conformance-negative-results.json` |
| Critic-driven fixes | 6 / 6 closed (CRITICAL #1 ablation void, CRITICAL #2 degenerate metrics, MAJOR #3 Cat C overstatement, MAJOR #4 Jonckheere wrong test, MAJOR #5 β-VAE confound, MAJOR #6 paper/JSON count mismatch) |

Cumulative on main HEAD `15efb95` : **479 commits**, DualVer
`C-v0.12.0+PARTIAL` at the time (per `CHANGELOG.md` ; this section
previously said `C-v0.10.0`, corrected 2026-10-25), test count and
coverage as audited 2026-05-10 in `STATUS.md` → *Test suite*.
Paper 1 v0.2 still points at PLOS Computational Biology as primary
venue, arXiv deposit ready.

---

## 2026-05-19 update — Paper 1 §8.4 prior-art extended + biophysical stratification (i)+(ii)

Paper 1 §8.4 ("Comparison with prior art") now lists **DVNC, NIR,
AER, and Liu 2024 HNN** as adjacent prior art and engages the
2026 PRH critiques (`platoscave2026` arXiv:2604.18572 ;
`aristotelianprh2026` arXiv:2602.14486). DR-3 substrate-agnosticism
is now explicitly anchored to the **local** form of PRH — mutual-kNN
against a capacity-matched random baseline, per nerve-wml empirical
evidence — rather than the unqualified global form. *Superseded wording (2026-10-23): DR-3 is now anchored to relational structure, not metric geometry (Paper 1 §8.4), and the 18.8× baseline is two i.i.d. Gaussian matrices (nerve-wml v1.9.0 script), not a capacity-matched or label-matched null.* DVNC is
positioned as a special case of nerve-wml's general portability. NIR
and AER are classified as orthogonal layers that could compile to
an E-SNN substrate without altering DR-0..DR-4.

A new sub-theory spec `docs/specs/2026-05-20-biophysical-stratification.md`
(280 lines, **non-revision contract** — never weakens DR-0..DR-4 /
N-1..N-5 / W-1..W-4) routes nine deep-research references into five
biophysical strata (coupled-field substrate, theta-gamma sequencing,
multimodal efficient + predictive coding, embodied sensorimotor
grounding, critical dynamics). This spec operates under the
**(i)+(ii) co-existent framing** agreed after the session:

| Item | Location | What |
|---|---|---|
| Paper 1 §8.4 extended | `docs/papers/paper1/full-draft.md` + `discussion.md` | 4 new prior-art rows (DVNC, NIR, AER, Liu 2024 HNN); new "2026 PRH critiques + global-vs-local refinement" paragraph anchoring DR-3 to local-form PRH |
| NEW sub-theory spec | `docs/specs/2026-05-20-biophysical-stratification.md` | 5 strata routing 9-10 (b′)-classified deep-research refs; non-revision contract; (ii) side of (i)+(ii) framing |

**(i)+(ii) framing** — DR-3 is preserved as **universal**:
`BioFieldWML` (in `nerve-wml`) is one conformant substrate among N
alongside MLX, LIF, and Transformer; this is the (i) side.
The new biophysical stratification spec is the **(ii) side**: a
family of empirical scaffolding beside framework-C, stratifying
biological evidence without weakening any axiom. OQ defaults applied:
OQ-1 BioFieldWML.step() = one synchronous Up-Down cycle (DR-0
preserved); OQ-2 STDP scoped to BioFieldWML (YAGNI bounded, not
revoked); OQ-3 spec scope = Paper 2 appendix scaffolding.

Follow-up: `dream-of-kiki#20` for paper1-fr EN→FR sync of PR #18
§8.4 changes.

---

## 2026-05-20 → 2026-05-21 session — Wave 3a Dream2Learn resolved + Wave 3b M1-M4 shipped

Session shipped **6 PRs + 2 direct commits** (master green at
`5e5582e`). Two work-streams advanced :

**Wave 3a — Paper 2 c-alert resolution.** PR #27 (`a55f3bc`)
ships a formal DR-3 separation proof for **Dream2Learn**
(`docs/proofs/dream2learn-dr3-separation.md`) : Dream2Learn does
**not** satisfy the Conformance Criterion (CC condition 1 typed-
interface failure ; DE / role-partition mismatch). The 2026-05-19
c-alert is resolved and Dream2Learn is reclassified from c-alert
→ category (a) baseline. §7.8 EN + FR updated, bib +
`calcagno2026`, glossary updated.

**Wave 3b — MLX latent-diffusion substrate (Track S).** Four
milestones closed :

| M | PR / commit | What |
|---|---|---|
| M1 | PR #29 (`92afef9`) | Plan (525 L, 6 milestones M1-M6, D1-D5 decisions) + DR-3 evidence skeleton v0.1 + OSF amendment draft for Q6JYN |
| M2 | PR #30 (`05f737f`) | `kiki_oniric/substrates/mlx_latent_diffusion.py` + `_diffusion/` E/U/σ class signatures only ; 8 tests, 98 % coverage. Track S chosen at M2 review |
| M3 | PR #31 (`4cd259c`) | Sampler R1 key tree (`mx.random.split`) + trainer + 3 DR conformance families (DR-3, DR-0, DR-1) + 3 R1 entries `apple_m5` (`pending_review`). DualVer `C-v0.23 → C-v0.24` framework + `C-v0.13 → C-v0.14` substrate-internal. +33 tests → 898 |
| M4 | direct `e17c17e` | `scripts/ablation_cycle3_diffusion.py` + `harness/diffusion_eval/{cifar100_split_loader,diffusion_metrics}.py` + 15 integration tests ; +11 tests → 914, coverage 89 %, smoke 1.3 s, R1 deterministic. PR #32 closed as superseded |

Operational PRs : PR #26 (`38fcefa`) B5 bounds-check on
`hierarchy_change.add` + `weight_delta`, closes #24 ; PR #28
(`2013176`) skip MLX-only tests on Linux runners (root
`conftest.py` `collect_ignore_glob` + Linux coverage gate
30 % / macOS nightly 90 %) — first green master CI since
2026-05-03 (current workflows: Linux gate 30 %, no coverage gate
in `r1-nightly.yml`, which uses `--no-cov`). Direct CI fix `5e5582e` follows M4.

**No empirical claim is advanced by Wave 3b at this stage** :
M3 ships R1 entries with `status: "pending_review"` (M5 GrosMac)
and `pending_remote_validation` (M1 Max). M5 (ablation pilot)
remains gated on 5 listed blockers ; M6 (paper integration)
follows M5.

---

## 2026-06-04 update — real 1.5B pilot GO (sub-powered) + E1 TOST harness + turnkey 35B pin

*Erratum 2026-06-19 / catalogue v3 (DOK-PB15): the GO figures below are
retracted — the positive composite delta (p_min p≈2.4e-20, p_equ p≈1.1e-19,
p_max p≈1.5e-19, n=20) is entirely carried by `mega_v2` via a fixture leak
(missing `tests/fixtures/mega_v2_sanity.jsonl` → 20-row fallback cycled at
n_samples=100, train content = eval content). Leak-free re-run shrinks the
signal ~3×; a small replay-specific signal survives but is a candidate only.
See STATUS.md CORRECTION banner and
`docs/milestones/pilot-cycle3-real-1p5b-CORRECTION-2026-06-19.md`.*

The cycle-3 real-weight pilot on `qwen3p5-1p5b-fp16` was extended from
5 to **20 seeds** (`docs/milestones/pilot-cycle3-real-1p5b.{json,md}`,
60 cells, `failed_cells=0`). **Verdict GO — but pipeline-validated,
sub-powered, and explicitly a 1.5B pilot, NOT the 35B claim.**

| Item | State |
|---|---|
| H1 vs baseline | rejected 3/3 (`p_min` p≈2.4e-20, `p_equ` p≈1.1e-19, `p_max` p≈1.5e-19, n=20) at α=0.0125 ; gain carried by `mega_v2` |
| E1 powered TOST harness | **delivered** — Hedges' g, SESOI g=0.29, α=0.0167 (Bonferroni), power analysis |
| Power deficit (honest) | **≈ 141 pairs** needed for 80 % power ; only 20 seeds available (`adequately_powered=False`) — **not** a nominal-power proof |
| 35B bf16 pin | **turnkey** — `qwen3p6-35b-bf16-local` resolves `repo_id` via `KIKI_35B_BF16_PATH` ; real 35B run **out of reach of the dev M1 Max (32 GB)**, ready on the Mac Studio — host powered down since 2026-10, run on hold |
| hellaswag fixture | **real** 200-item `rowanz/val` replaces a degenerate 8-item fallback (was saturating ≈1.0) ; now ≈0.38–0.42, gain isolated to `mega_v2` |
| mmlu loader | **audited, no silent fallback** — raises `ValueError` on missing fixture ; 0.91 is on a real "sanity" subset |

No DualVer bump — this is an FC/pilot result; EC stays **PARTIAL**.
The GO is reported as *GO pipeline-validated, sub-powered* and must
not be presented as a nominal-power result, nor as the 35B claim.

**35B run: abandoned 2026-10-30 (PI decision)** — see
`docs/milestones/e1-35b-go-rule-2026-10-28.md`.

---

## What this repo is

- **Research code**, not a product. Correctness > performance.
- Python 3.12+, `uv`-managed. MLX backend on Apple Silicon.
- Two artifacts in one tree:
  - The **formal framework C** — 8 primitives, 4 channels, DR-axioms, Conformance Criterion.
  - The **`kiki_oniric`** substrate, forked from `kiki-flow-core`, implementing Track A.
- Dual-axis versioning (**DualVer**): `C-vX.Y.Z+{STABLE,UNSTABLE}` — the formal axis (FC) and the empirical axis (EC) bump independently. See `docs/specs/2026-04-17-dreamofkiki-framework-C-design.md` §12.

## Versioning (single source of truth)

- The framework version is the DualVer string `C-vX.Y.Z+{STABLE,PARTIAL,…}` (spec §12). Its **single source of truth is the most recent released heading of `CHANGELOG.md`** ; `STATUS.md` → *Version* mirrors it.
- `pyproject.toml` `version` and `CITATION.cff` `version` carry the FC triple `X.Y.Z` of that DualVer (the SemVer alias) ; `CITATION.cff` `date-released` is the date of that CHANGELOG heading. Substrate-internal versions (e.g. `MLX_LATENT_DIFFUSION_SUBSTRATE_VERSION`) never drive `pyproject.toml`.
- A DualVer bump is one commit that touches `CHANGELOG.md`, `STATUS.md`, `pyproject.toml`, `uv.lock` and `CITATION.cff` together (and `.zenodo.json` once one is added — there is none yet ; a Zenodo deposit exists, archived from the GitHub release `v0.9.2` : concept DOI [10.5281/zenodo.19701355](https://doi.org/10.5281/zenodo.19701355)).
- Git tags `v0.9.0`–`v0.9.2` (April 2026) predate this rule ; the last GitHub release is `v0.9.2`. New tags follow `vX.Y.Z` = the FC triple.
- Test counts and coverage are never hand-written here : cite the CI run or a dated `STATUS.md` snapshot.

Alignment applied 2026-10-25 (issue #55) : `C-v0.25.0+PARTIAL` ↔ `0.25.0` (previously README `C-v0.24.0`, `pyproject.toml` `0.23.0`, `CITATION.cff` `0.10.0`, `AGENTS.md` `0.22.1`).

## Repo layout

| Directory | Content |
|---|---|
| `docs/specs/` | Master design + framework C spec (canonical) |
| `docs/invariants/` | I / S / K families — every runtime guard cites one |
| `docs/proofs/` | Formal proofs (DR-0..DR-4, conformance) |
| `docs/glossary.md` | Canonical terminology — don't invent synonyms |
| `kiki_oniric/` | Substrate — 8 primitives, 4 channels, 3 profiles |
| `harness/` | Shared eval harness, stratified matrix, bit-exact run registry |
| `docs/papers/` | Paper 1 (formal) + Paper 2 (ablation) drafts |
| `tests/` | Unit + conformance (axioms, invariants) — coverage gate 40 % (`pyproject.toml`), 30 % in Linux CI |
| `scripts/` | Milestone drivers, one per G-gate |
| `ops/` | Submission checklists, outreach templates |

Nested `CLAUDE.md` files give agent-specific guidance per directory.

## Read-first context

Before touching code or claims:

1. `STATUS.md` + `CHANGELOG.md` — current sprint, gate, DualVer version, open actions.
2. `docs/specs/2026-04-17-dreamofkiki-master-design.md` — vision, 5 tracks, 28-week cycle, G1..G6 gates.
3. `docs/specs/2026-04-17-dreamofkiki-framework-C-design.md` — formal framework, axioms, conformance.
4. `docs/glossary.md` — canonical terms.

## Reproducibility contract (R1)

`harness/storage/run_registry.py` enforces bit-stability:

```
(c_version, profile, seed, commit_sha) → run_id   (SHA-256 slice, 16 hex)
```

Every experimental claim in either paper resolves to a registered `run_id` or a proof file. Benchmarks ship with `.sha256` digests. Seeds are never edited in place — add a new seed and register a new run.

## Install

```bash
git clone https://github.com/hypneum-lab/dream-of-kiki.git
cd dream-of-kiki
uv sync --all-extras
```

Python 3.12+, macOS arm64 (MLX) or Linux x86_64 (CPU fallback).

## Reproduce in one command

**Install** — `git clone https://github.com/hypneum-lab/dream-of-kiki.git && cd dream-of-kiki && uv sync --all-extras`
(Python ≥ 3.12 via uv ; Linux x86_64 CPU-only is enough for the conformance layer).

**Run** — `uv run pytest tests/conformance/ --no-cov`
(`--no-cov` is required : the `pyproject.toml` coverage gate otherwise fails any sub-suite on exit code.)

**Expected output** — `45 passed, 2 skipped` on Linux (the 2 skips `importorskip` MLX ; the MLX-coupled
DR-3 / DR-4 / diffusion conformance files are dropped by `conftest.py` off Apple Silicon).
The CI suite `uv run pytest --cov-fail-under=30` gives `536 passed, 22 skipped`, coverage 47 %.

**Duration & host** — ~6 s (65 s for the CI suite) on Ubuntu 24.04, 8 vCPU, no GPU, Python 3.14 (measured 2026-10-25, commit `e22d2a7`).

**Full reproduction** (R1 bit-exact hashes, pilots, figures) needs Apple Silicon + MLX — see
`tests/reproducibility/REBASELINE_NOTE.md`, `docs/milestones/conformance-matrix.md` (C1–C3 matrix)
and `docs/milestones/q2-conformance-negative-2026-05-10.md`.

## Validate the pipeline (synthetic)

The drivers below run **pipeline validation on synthetic data** —
they are not a reproduction of empirical paper results. For the
empirical numbers, see the milestone files committed under
`docs/milestones/` and the R1 nightly run history.

```bash
# Pipeline-validation drivers — seeds 42 / 123 / 7 fixed in script
uv run python scripts/ablation_g4.py   # G4 synthetic ablation (C1–C3 pipeline)
uv run python scripts/pilot_g2.py      # G2 synthetic pilot (MLX required)
uv run python scripts/conformance_matrix.py  # C1–C3 conformance matrix

# Conformance test suite (axioms + invariants) — no-cov bypasses coverage gate
uv run pytest tests/conformance/ -v --no-cov
```

The G4 ablation, G2 pilot and conformance-matrix drivers write their reports
under `docs/milestones/`.

Other drivers : `scripts/pilot_cycle3_*.py`, `scripts/ablation_cycle3*.py`,
`scripts/run_q2_conformance_audit.py`.

## Public resources (planned)

- Dashboard: [`dream.saillant.cc`](https://dream.saillant.cc) (public read-only)
- Models: `huggingface.co/clemsail/kiki-oniric-{P_min,P_equ,P_max}`
- OSF pre-registration: H1-H4 locked at S3
- Zenodo DOIs: harness + models + datasets

## AI assistance (transparency)

This repository is developed by a one-person lab with AI assistants
used as tools, never as authors:

- **Claude Code (Anthropic)** assists with code, documentation,
  operations and literature search in interactive sessions driven by
  the PI.
- **Codex CLI (OpenAI, `gpt-6.1-sol` / `gpt-6-astra`)** runs
  independent review passes before a release, a pre-registration or a
  submission; the briefs, reports and verdict tables are published next
  to the reviewed material whenever a pass is run.

Every scientific claim, verdict and pre-registration decision is taken
by the PI; results are reproduced by the test suite and CI, and review
reports are evidence, not endorsements. No model is listed as a
co-author of a publication or as a co-author of a commit.

## Citation

Machine-readable metadata : `CITATION.cff` (single author, version
`0.25.0`). Paper 1 draft v0.2 is frozen at tag
[`paper-1-v0.2-arxiv`](https://github.com/hypneum-lab/dream-of-kiki/releases/tag/paper-1-v0.2-arxiv) (no arXiv deposit yet ; as of 2026-11-15 this tag is not archived on Zenodo — the Zenodo software archive is concept DOI [10.5281/zenodo.19701355](https://doi.org/10.5281/zenodo.19701355), resolves to the latest archived version, currently `v0.9.2` of 2026-04-23, MIT) :

```bibtex
@unpublished{dreamofkiki-2026,
  author = {Saillant, Clément},
  title  = {dreamOfkiki: A Substrate-Agnostic Formal Framework for
            Dream-Based Knowledge Consolidation in Artificial
            Cognitive Systems},
  year   = 2026,
  url    = {https://github.com/hypneum-lab/dream-of-kiki},
  note   = {Paper 1 draft v0.2 ; software version 0.25.0
            (DualVer C-v0.25.0+PARTIAL) ; MIT code + CC-BY-4.0 docs ;
            OSF pre-registration DOI 10.17605/OSF.IO/Q6JYN}
}
```

## Related repos

| Repo | Relation |
|---|---|
| [**kiki-flow-research**](https://github.com/hypneum-lab/kiki-flow-research) | Upstream — Wasserstein flow engine, `kiki_oniric` forked from `kiki_flow_core` |
| [**micro-kiki**](https://github.com/hypneum-lab/micro-kiki) | Sibling — MoE-LoRA routing system consuming consolidated profiles |

## Contributing

Research-first discipline:

- Axioms / invariants are load-bearing — cite the ID (`DR-1`, `S2`, `I4`) in every guard, test, and commit message that enforces one.
- DualVer bumps require either a proof (formal axis) or a gate result (empirical axis). Both axes are recorded in `CHANGELOG.md`.
- No AI co-authorship trailer. Authorship byline: *Clément Saillant* (single author, as in `CITATION.cff`).

## Agent handoff

See the [research handoff](docs/hypneum-agent-handoff-2026-12-27.md) for fixture, reproducibility, and empirical-claim boundaries. `STATUS.md` remains authoritative.
