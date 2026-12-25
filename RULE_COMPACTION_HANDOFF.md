# RULE_COMPACTION_HANDOFF.md — work in flight on the rule compaction line

Read this after `CLAUDE.md` and before touching anything on the rule compaction line
(`klamecki/adaptive-rule-compacting`). `docs/RULE_COMPACTION.md` defines the thesis, the binding
measurement rules and the plan; `experiments/rule-compaction/README.md` holds the registrations and
the submission procedure. This file records what is running now, what the user decided, and what
the next agent must do. Update it whenever the state below changes.

## What is running now

Nothing. The queue is empty (checked 2026-12-25); 1,168,257 CPU-seconds of the grant are used
(324.5 of 500 CPU-hours). No clone is pinned.

## Completed: reliability threshold measurement (1,260 runs, commit `927cbc7`)

Registration `reliability-protocol.json`, approved by the user on 2026-12-22. It answers the
supervisor's question: is rule reliability a necessary condition, how does it affect knowledge, and
does a lower threshold help. Maze4 and Woods14, seven agents, nine arms, seeds 42-51, validation
block; `none` and guarded A2 at 0.9 come from `online-grid`. All runs ended with exit 0, using about
23 CPU-hours. Local copy `local/rule-compaction/cluster-runs/reliability-grid`; tables and contrasts
in `local/rule-compaction/results/reliability/`; the Polish answer is section 5 of
`local/rule-compaction/documents/warunek-kompaktowania.md`.

- **A lower `theta_r` alone barely changes A2.** Its subsumer must be unmarked, so it has never
  failed, and experience above 20 then implies quality of at least 0.82. The operator
  `quality_subsumption` drops the mark condition; there the threshold decides on its own.

Mean paired differences over the 14 maze-agent cells, with 95% intervals over seeds:

| contrast | final knowledge | final success | population |
|---|---|---|---|
| A2, 0.5 against 0.9 | -0.0001 [-0.0004, +0.0003] | +0.003 [-0.005, +0.010] | -0.2% |
| no mark, unguarded, 0.5 against 0.9 | -0.0002 [-0.0012, +0.0008] | +0.001 [-0.005, +0.006] | -1.5% |
| no mark, unguarded, 0.1 against 0.9 | -0.0013 [-0.0023, -0.0002] | +0.004 [-0.001, +0.010] | -4.9% |
| no mark, guarded, 0.1 against A2 | +0.0004 [-0.0002, +0.0010] | +0.004 [-0.005, +0.013] | -0.4% |
| A2 unguarded against guarded, both 0.9 | +0.0001 [-0.0007, +0.0010] | -0.070 [-0.078, -0.062] | -24.8% |

- **Reading:** reliability of the subsumer is not necessary for keeping knowledge in the tested
  range, and lowering the threshold does not help. The value guard, not the threshold, protects
  success. Keep 0.9.
- **Limits:** tuning mazes and the validation block only; experience, action, effect and inclusion
  conditions stayed; no multiplicity correction. `knowledge` covers only moves that change the cell.
- **Not run:** the release gates and clippy on the new operator (only `cargo check`, its unit tests
  and the release build).

## Completed: final evaluation (test block, seeds 42-61, 4080 runs)

### Readings (Maze5-7, 20 seeds, paired with `none`)

Registered "helps" criterion, number of claim mazes that meet it:

| agent | blind CRACS | A1 | A2 | A2+A4 |
|---|---|---|---|---|
| ACS2 | 0 | 0 | 0 | - |
| ACS2ER | 0 | 0 | 0 | 0 |
| ACS2HER | 0 | 1 | 3 | 0 |
| each of the four ACS2VCP variants | 0 | 3 | 3 | 0 |

- **A2 on ACS2VCP:** population 0.33-0.46 and cost 0.43-0.58 of `none`; the worst maze loses 0.009
  final success and 0.002 knowledge.
- **A2 on ACS2 and ACS2ER** loses 0.134 and 0.037 final success (median over mazes).
- **A1 on ACS2HER is borderline:** 3/3 on validation, 1/3 on test with the same 20 seeds, so the
  choice of pairs decides it.
- **Limits of the claim:** the criterion is on means. ACS2VCP k4 with A2 has a small significant
  drop of 0.006 on Maze7, and the lower end of the 95% interval of the final success difference
  passes -0.01 in 5 of 12 A2 cells. "The mean loss is at most 0.01" is supported; "no effect" is not.
- **Audits, six mazes:** A1 0 of 8,972 and A2 0 of 9,084 violated; blind CRACS 3,288 of 4,742;
  A2+A4 14,098 of 20,164.
- **Data:** all four parts are in `local/rule-compaction/cluster-runs/`, tables from `analyze.py` in
  `local/rule-compaction/results/evaluation-test/`, and the Polish report has the test-block section.

### How it ran

**Final evaluation on the test block** (registration
`experiments/rule-compaction/evaluation-protocol.json`, approval `evaluation-approval.json`,
2026-12-07; the user asked to run the test set to confirm the grid).

- **Scope:** the online grid's arms, trigger and specifications, unchanged, on seeds 42-61. Rows
  carry all three evaluation blocks, and the claims read `test` on Maze5-7. That gives 4080 runs
  in four parts of five seeds. Each part has 42 chained arrays, one per maze and agent, of 20-25
  runs each.
- **Limits:** the online rule applied to the ten-seed grid's maximum CPU minutes.
- **Reservation and expected use:** 191 CPU-hours per part, 761 over all four parts. That is
  more than the grant has left, so the parts are separate roots and admitted one by one.
  Expected real use is about 153 CPU-hours.
- **Submission:** at measurement commit `b98178b` (parts 2-4 with operations from `7d9a257`,
  see below), binary SHA-256 `d370acd1aeb3e28414acf367046098bec05e27c478668a3c25265fc9370b6085`. Roots:
  `~/compaction_runs/evaluation-part-{1..4}`.
- **Autopilot** `~/acs2-smoke/autopilot-evaluation.sh` (log
  `~/acs2-smoke/autopilot-evaluation.log`, lock `autopilot-evaluation.lock`). For each part in
  order it waits until used + queued + part reservation fits the grant. It then prints the
  manifest, runs `submit.py`, which stops at the 500-job limit, and calls `resume()` every 10
  minutes until all 42 arrays are in, then moves to the next part.
- **When it stops:** on `DependencyNeverSatisfied` (a failed or timed-out run breaks its part's
  `afterok` chain), on a `STOP` file in any part root, or on an empty ledger.
- **State at start (2026-12-07 22:45):** part 1 had 21 arrays queued, and the first 57 runs had
  ended with exit 0 and rows carrying the training, validation and test blocks.
- **Part 1 finished (2026-12-08):** 1020 of 1020 runs, all with exit 0.
- **Restart on 2026-12-08:** part 2 was first refused at 00:54. Part 1 was fully submitted but
  still filled the 500-job queue, and the autopilot checked only the grant, so the first
  `sbatch` of part 2 failed and left an empty ledger. That root held no jobs and no result files.
  It was removed and the autopilot was restarted at 19:52. It now also waits until at most 450
  jobs are queued before it opens a part. Part 2 then had 20 arrays queued.
- **Part 2 stopped on 2026-12-08 21:19.** All 25 elements of its array 17 got an error from
  `scontrol show job` for their own allocation in `grid_launch.py`, which was a transient
  controller failure. They wrote `STOP`, which killed three running runs (exit -15, "shared
  study STOP"). The next array became `DependencyNeverSatisfied` and the autopilot exited. 410 of
  1020 runs had finished.
- **Part 2 resubmitted on 2026-12-12**, as the user chose: cancel and repeat the whole part. The
  18 dead arrays were cancelled. The stopped root was moved to
  `~/compaction_runs/stopped-evaluation-part-2-attempt-1`, with a local copy under the same name,
  and is kept as an archive and not analysed. Its name must not match `evaluation-part-*`,
  because the autopilot stops on any `STOP` file under that pattern. At 11:11, part 2 had 21
  arrays queued.
- **Part 2 stopped again on 2026-12-12 13:19**, in the same way. In assignment 23
  (`maze7_c10_pairs_none_acs2her`), `srun` got "Socket timed out" and `scontrol show job` failed,
  so `STOP.json` was written and all 25 elements failed. The next array (`6573880`) became
  `DependencyNeverSatisfied` and the autopilot exited at 13:22. 555 of 1020 runs had finished;
  17 arrays still sit in the queue and will never start. Parts 3 and 4 were never opened.
  Checked on 2026-12-15: nothing had run since; 649,798 CPU-seconds of the grant used.
- **Part 2 attempt 3 (2026-12-15 22:25) failed at once and is archived** as
  `~/compaction_runs/stopped-evaluation-part-2-attempt-3` (not analysed). The clone had been
  moved to `7d9a257`, but the binary reports the commit it was built from, and `collect.py`
  refused every run (`commit: expected 7d9a257…, got b98178b…`). The binary embeds its commit,
  so the measurement clone must stay at the binary's commit.
- **Part 2 attempt 4 running since 2026-12-15 22:34.** Commit `7d9a257` makes `grid_launch.py`
  retry `scontrol show job`, and `grid_job.sh` rerun `srun` only while the launcher has not
  started (it touches `logs/launched-<job>`), so a real failure still writes STOP. Layout:
  - measurement clone `~/acs2-rust` back at `b98178b`, clean; the plan's `measurement_commit` is
    `b98178b` and the binary is unchanged (`d370acd1…`);
  - operations clone `~/acs2-ops` at `7d9a257` (with a copy of `.env`): `submit.py` takes
    `grid_job.sh` and `grid_launch.py` from its own directory, so jobs run the fixed launcher;
  - the autopilot (backup `autopilot-evaluation.sh.before-ops`) runs `execution.py`,
    `submit.py` and `resume()` from `~/acs2-ops`, passes `--repo ~/acs2-rust`, and loops over
    parts 2-4 only, since part 1 is complete.
  - At 22:40, 51 runs had finished with exit 0 and 11 of 11 rows, with no STOP.
- **All four parts finished (last run 2026-12-16 08:01).** Checked on 2026-12-19: 4080 of 4080
  runs with exit 0, no failure, `rows_seen == rows_expected` (850 runs per part with 11 rows, 170
  with 12, the same split in every part), and no STOP file in any part root. The queue is empty
  and the autopilot exited after submitting part 4. Run CPU time was 155.2 CPU-hours, and the
  longest run took 19.4 minutes. The grant stood at 1,085,189 CPU-seconds used. The second
  stopped attempt of part 2 is archived on the cluster as
  `~/compaction_runs/stopped-evaluation-part-2-attempt-2` (not analysed). The two clones are no
  longer pinned.

## Completed: online compaction grid (seeds 42-51, 2040 runs, commit `cde006c`)

Registration `experiments/rule-compaction/online-protocol.json`, approval `online-approval.json`
(2026-12-03).
- **Arms:** five; plain ACS2 has no A2+A4.
- **Submission:** at binary SHA-256
  `8b0eed6555175de6cfdd575e5e84922a3a64881382459bbc9d44b1df499d17ab`, incrementally. The
  autopilot `~/acs2-smoke/autopilot-online-grid.sh` placed all 18 arrays by 2026-12-04 02:29
  around the 500-job `AssocMaxSubmitJobLimit`.
- **Outcome:** all 2040 runs ended with exit 0 and a full set of rows.
- **Data:** root `~/compaction_runs/online-grid` on the cluster, and the local copy in
  `local/rule-compaction/cluster-runs/online-grid` (2.0 GB).
- **Figures:** `local/rule-compaction/figures/online_<maze>.{png,pdf}`, drawn with
  `--success --cost`. These replaced the pilot's figures.
- **Report:** the Polish report `local/rule-compaction/documents/raport/raport-kompaktowanie.pdf`
  holds the full tables.

### Readings (validation block; the test block is untouched)

- **Cost:** 76.4 CPU-hours of run time. The longest run took 17.3 minutes (maze7), and peak RSS
  was 17 MiB. The grant stood at 353,773 CPU-seconds used after the grid.
- **Population and cost** are medians over agents and mazes of the ten-seed mean ratio to `none`
  at the end. They match the pilot.

  | arm | population | cost |
  |---|---|---|
  | blind CRACS | 0.27 | 0.34 |
  | A1 | 0.38 | 0.45 |
  | A2 | 0.39 | 0.45 |
  | A2+A4 | 0.27 | 0.38 |

- **Knowledge:** unchanged by every arm (worst ten-seed mean difference -0.008). Coverage loss
  was 0 in every audit.
- **Audits** (observe mode):

  | arm | violated / total | max value change | max greedy change |
  |---|---|---|---|
  | blind CRACS | 1646 / 2364 | 715 | 0.33 |
  | A1 | 0 / 4489 | 0 | 0 |
  | A2 | 0 / 4537 | 0 | 0 |
  | A2+A4 | 7011 / 10033 | 1000 | 0.03 |

- **A1 matches A2.** The same population, cost and success to two decimals, and 630k against
  624k removed rules in total. With δ = 0 the value guard admits only merges whose values agree,
  which is in effect mature subsumption.
- **Registered "helps" criterion on Maze5-7.** The criterion needs at least 30% fewer tests and
  knowledge and success, both mean and final, no more than 0.01 below `none`, using ten-seed
  means.
  - A1 and A2 meet it on 3/3 mazes for all four ACS2VCP variants.
  - ACS2HER meets it on 3/3 with A1 and 2/3 with A2. Maze6 misses it, with a final ΔS of -0.018.
  - Blind CRACS, A2+A4, ACS2 and ACS2ER meet it on 0/3.
  - This is a validation reading. The registered final claim uses the test block and seeds
    42-61.
- **Success split by goal relabelling.** Under A1 and A2, plain ACS2 loses about 0.12 final
  success (a significant drop on 4/6 mazes) and ACS2ER about 0.03 (3/6). ACS2HER and every
  ACS2VCP variant lose nothing. ACS2VCP reuses ACS2HER's hindsight relabelling
  (`acs2-agents/src/acs2vcp/mod.rs`).
- **Blind CRACS** lowers success for every agent on every maze, a significant drop in 41 of 42
  cells.
- **A2+A4** lowers final success by 0.02-0.06 for every agent, a significant drop on 3-5 of 6
  mazes. The drop grows late, so the trajectory mean hides it.
- **Scratch analysis:** the per-run summaries were extracted by a scratch script and were not
  kept. It reads `completion.json` and `rows.jsonl` from each run directory, and the arm label is
  the directory name with its `_acs2vcp_k2`/`_acs2vcp_k4`/`_other` class suffix removed.

## Completed: online pilot (seed 42, 162 runs, commit `d3b971f`)

Root `~/compaction_runs/online-pilot`, local copy `local/rule-compaction/cluster-runs/online-pilot`.

### Readings (one seed; not claims)

- **Cost:** 6.24 CPU-hours in total. The longest run took 16.5 minutes (maze7); the longest per
  maze were maze4 7.3, maze5 13.8, maze6 15.6, maze7 16.5, woods14 4.8 and mazema 2.1 minutes.
  Peak RSS was 16 MiB.
- **Population and cost** are medians over agents and mazes, relative to `none` at the end.
  - Blind CRACS: population 0.27, perception tests plus compaction work 0.33.
  - A2: population 0.38, cost 0.46.
  - A2+A4: population 0.28, cost 0.38.
- **Knowledge** is unchanged by every arm (final difference median 0.000, worst -0.022).
- **Audits** (observe mode).
  - A2: 469 audits, 0 violations.
  - Blind CRACS: 178 of 259 audits violated. The largest value change was 413, and up to 29% of
    greedy actions changed.
  - A2+A4: 729 of 1038 audits violated, with a value change of up to 1000. Coverage loss was 0
    in every audit.
- **Held-out success** (validation block) is where the arms differ.
  - Blind CRACS lowers it for every agent on all six mazes.
  - A2 leaves it unchanged for ACS2HER and all ACS2VCP variants (0 or 1 of 6 mazes below -0.01
    in mean success).
  - A2 lowers it for plain ACS2 on 5 of 6 mazes; the final point drops by about 0.2. ACS2 has
    no memory, so its audit is skipped.
  - ACS2ER is in between, on 3 of 6 mazes.
- A likely mechanism, not yet tested: knowledge and the values at the moment of reduction are
  preserved, but the general subsumer keeps learning one reward estimate across every state the
  removed specific rules covered, so values drift after the reduction. The audit only sees the
  moment of reduction.

## Next steps (each needs the user's go-ahead if it is a new phase)

1. Test the value-drift mechanism behind the ACS2 and ACS2ER success loss under A1 and A2. One
   way is an audit at the next checkpoint, not only at the moment of reduction. Check whether
   relabelled replay is what protects ACS2HER and ACS2VCP.
2. Generate removed-rule examples from a full-length run on the cluster, not on the laptop, with
   `acs2-measure/examples/compaction_examples.rs`.
3. Design the adaptive trigger with A2 as the operator.

Do not write that an arm "plateaus" or "removes little" from a single seed or an early
checkpoint (`CLAUDE.md`, "The failure mode this project keeps hitting").

## What the user decided (2026-11-30)

The supervisor consultation of 2026-11-25 asked for:
- population-size plots and knowledge plots, stacked on a shared time axis;
- a readable record of the compaction rules used;
- more mazes;
- a comparison with other methods (Zemła's ACS2VCP, CRACS and similar).

The user then decided:
- **Mazes:** all six mazes, including maze5, maze6 and maze7. The `test` block stays untouched
  for the final claims.
- **Agents:** all seven.
- **Methods:** no compaction (the baseline, including Zemła's ACS2VCP), blind CRACS (the
  literature method), A2, and A2+A4. Guarded CRACS (A1) and the dynamic thresholds (A5) were not
  chosen for the online comparison.
- **Rule record:** both the operator definitions and real examples of removed rules.
- **A1 added (2026-12-03):** guarded CRACS joined the grid's arms, so there are more methods
  to compare.
- **Grid result reported (2026-12-07):** the Polish PDF report was updated with the ten-seed
  grid. No new phase has been chosen yet.
- **CPU ceilings are not binding:** "if it is more, that is fine". Do not shrink arms or seeds to
  fit a ceiling. If a run times out, raise its limit and re-register. A new phase or a new grid
  still needs the user's approval.

## Personal working material: `local/rule-compaction/` (git-ignored, never committed)

The user wants this material inside the repository directory and never loose on the Desktop or in
the home directory. `/local/` is in `.gitignore`, so nothing there reaches the public repository.
Put every new figure, Polish document or pulled run root here, and nowhere else.

- `documents/konsultacja-kompaktowanie-regul.md`: the user's notes for the consultation, in
  Polish, with the shadow results.
- `documents/reguly-kompaktowania.md`: operator definitions and removed-rule examples, in Polish,
  for the user and the supervisor.
- `figures/`: the figures. The `shadow_*.png` and `shadow_*.pdf` files are drawn from the shadow
  grid.
- `cluster-runs/`: the local copy of the cluster result roots (`shadow-grid`, the shadow pilots,
  `online-pilot` and `online-grid`). On the cluster they stay in `~/compaction_runs/`.

## Cluster procedure and traps

- The account lives in `.env`; read it through `tools/cluster_env.sh`. The cluster clone is
  `~/acs2-rust`, used by this line only. It must be clean and at the submitted commit.
- **Build** in a SLURM job, never on the login node, which kills the build at its 1 GB limit:
  `cd ~/acs2-smoke && sbatch -A "$WCSS_ACCOUNT" build.sh`. That builds the static musl
  `acs2-measure` at the clone's `HEAD` and prints its SHA-256.
- **Submit** through `experiments/grid/submit.py` as the README describes. For online
  manifests, pass `--approval ~/acs2-rust/experiments/rule-compaction/online-approval.json`.
- **SSH:** the login node allows at most 4 new connections per minute. Reuse one connection
  (`-o ControlMaster=auto -o ControlPath=~/.ssh/cm-wcss-%r@%h -o ControlPersist=20m`) and poll
  no more often than every 5 minutes.
- **rsync from macOS** needs an absolute remote path, for example
  `rsync -a "$WCSS_USER@$WCSS_HOST:/home/$WCSS_USER/compaction_runs/" local/rule-compaction/cluster-runs/`.
  A relative `host:compaction_runs/` was parsed wrongly.
- **Outage on 2026-11-30:** the home directory was briefly missing on the login node (autofs did
  not mount it), and `sbatch` and `squeue` were absent from the `PATH`. It recovered within
  about an hour. If it happens again, wait. If it persists, the user writes to the WCSS
  helpdesk; agents do not.
- **Queue limit:** at most 500 queued jobs per account (`AssocMaxSubmitJobLimit`), and every
  array element counts. A grid larger than that is submitted incrementally with `resume()`.
- **zsh on the laptop:** inside double quotes, `$VAR:e` applies zsh's extension modifier. Write
  `${VAR}:experiments/...` in commands that build `git show` paths.
- The grant is checked with `sshare -U -u "$WCSS_USER" -A "$WCSS_ACCOUNT" -o RawUsage -n`.
  About 6.3 CPU-hours had been used before the online pilot.

## Laptop

The user's laptop is a MacBook Air. Allowed:
- `cargo check`;
- narrow debug unit tests;
- the Python unit tests;
- tiny smoke runs (cap 5, a few hundred interactions).

Full gates, clippy, release builds and every experiment run on the cluster.

## Known caveats of the current code

- `plots.py` groups seeds by `nominal_step`, because `actual_steps` overshoots each target by
  less than the cap and differs between seeds. It reads the arm from
  `agent_parameters.compaction.operators` in the row.
- `compaction_examples.rs` has passed `cargo check` only. Clippy and the release gates have not
  run on it.
- In the example's A4 output, the same evidence sample is audited twice in a row, so rules the
  sample never touches all count as idle. That count is not a result about A4.
- The open questions listed in `docs/RULE_COMPACTION.md` still apply: compacting wrappers cannot
  resume from a checkpoint, and compaction wall time cannot be separated from `train_episode`.
