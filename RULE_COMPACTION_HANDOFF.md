# RULE_COMPACTION_HANDOFF.md — work in flight on the rule compaction line

Read this after `CLAUDE.md` and before touching anything on the rule compaction line
(`klamecki/adaptive-rule-compacting`). `docs/RULE_COMPACTION.md` defines the thesis, the binding
measurement rules and the plan; `experiments/rule-compaction/README.md` holds the registrations and
the submission procedure. This file records what is running now, what the user decided, and what
the next agent must do. Update it whenever the state below changes.

## What is running now

**Online compaction grid** (registration `experiments/rule-compaction/online-protocol.json`,
approval `online-approval.json`, 2026-12-03).

- Seeds 42-51, six mazes, seven agents, five arms: none, blind CRACS, guarded CRACS (A1), A2,
  and A2+A4. Plain ACS2 runs four arms; it has no A2+A4. That gives 2040 runs in 18 chained arrays.
  Each maze has three arrays by agent cost: `acs2vcp_k4` with 50 runs, `acs2vcp_k2` with 50, and
  the rest with 240. The hard reservation is 387 CPU-hours; the expected real use is about
  80 CPU-hours.
- Submitted at commit `cde006c`, binary SHA-256
  `8b0eed6555175de6cfdd575e5e84922a3a64881382459bbc9d44b1df499d17ab`. Root on the cluster:
  `~/compaction_runs/online-grid`. The cluster clone must stay at `cde006c` until the grid
  finishes, because resume checks the clone's `HEAD` against the plan.
- **Submission is incremental.** The account allows at most 500 queued jobs
  (`AssocMaxSubmitJobLimit`, and every array element counts). `submit.py` placed the first five
  arrays (440 runs) and stopped. The autopilot `~/acs2-smoke/autopilot-online-grid.sh`, started
  with `nohup setsid` on the login node, calls `resume()` every 10 minutes until all 18 arrays
  are in. Its log is `~/acs2-smoke/autopilot-online-grid.log`. Refusals are recorded in
  `submission-events.jsonl` in the root.
- The autopilot imports `grid_resume.py` from `~/acs2-smoke/online-grid-resume/`, a copy taken
  from commit `2a8110d`, which logs events to the root when a plan has no `budget_scope`. Every
  other module, and `grid_job.sh` on the nodes, still comes from the frozen clone.
- To stop it, kill the script and its `sleep`; the `sleep` holds the flock on
  `autopilot-online-grid.lock`. To stop the grid, put a `STOP` file in the root.

**Next steps:**
1. When the grid finishes, pull it to `local/rule-compaction/cluster-runs/online-grid`.
2. Draw the figures with `--success --cost`.
3. Update the Polish PDF report in `local/rule-compaction/documents/raport/` with the ten-seed
   results.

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

## Next steps after the grid

1. Generate removed-rule examples from a full-length run on the cluster, not on the laptop, with
   `acs2-measure/examples/compaction_examples.rs`.
2. Test the value-drift mechanism behind the plain ACS2 success drop. One way: an audit at the
   next checkpoint, not only at the moment of reduction.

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
  and later `online-pilot`). On the cluster they stay in `~/compaction_runs/`.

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
