# RULE_COMPACTION_HANDOFF.md — work in flight on the rule compaction line

Read this after `CLAUDE.md` and before touching anything on the rule compaction line
(`klamecki/adaptive-rule-compacting`). `docs/RULE_COMPACTION.md` defines the thesis, the binding
measurement rules and the plan; `experiments/rule-compaction/README.md` holds the registrations and
the submission procedure. This file records what is running now, what the user decided, and what
the next agent must do. Update it whenever the state below changes.

## What is running now

**Online compaction pilot** (registration `experiments/rule-compaction/online-protocol.json`,
approval `online-approval.json`, 2026-11-30).

- Seed 42; six mazes of `maze-pairs-v1` (maze4, maze5, maze6, maze7, woods14, mazema), all
  evaluated on the `validation` block; seven agents (acs2, acs2er, acs2her, acs2vcp_k2,
  acs2vcp_k4 at temperature 24, and the uniform k=2/k=4 controls).
- Arms: `none` (plain run name), blind CRACS, exact mature subsumption (A2), and A2 then idle
  pruning (A4, `idle_audits` 3). Plain ACS2 has no memory, so it runs the first three only. All
  compaction is periodic every 50,000 interactions, per head for ACS2VCP, with an audit in
  `observe` mode (records, never rejects).
- 162 runs in six chained arrays of 27, submitted at commit `d3b971f`, binary SHA-256
  `2eb5bce02e4392c1042fc1cf16f7619562645d9d96490856bed2a3e8c93bb056`.
- Result root on the cluster: `~/compaction_runs/online-pilot`.
- Last reading (2026-11-30, evening): 49 of 162 runs had completed, with no failures and no
  timeouts. The longest had taken 7 min 54 s against array limits of 34 to 72 minutes.

## Next steps

1. Wait until the queue is empty. Check with `sacct` that every element `COMPLETED`, then pull
   the root to `local/rule-compaction/cluster-runs/` with rsync, without deletion (see the
   traps below).
2. Draw the comparison figures:
   `uv run --project tools python -B experiments/rule-compaction/plots.py --mode online --out local/rule-compaction/figures local/rule-compaction/cluster-runs/online-pilot`
   (add `--cost` for cumulative perception tests). Population is on top, knowledge below, on a
   shared log axis of interactions, as the supervisor asked.
3. Report the measured cost (CPU time per run, per maze and per agent) beside the registered
   limits. Note how many reductions fired, how much each arm removed, and the audit's
   violations. The blind CRACS arm is expected to change values.
4. Re-register the ten-seed grid (seeds 42-51, `online-grid`, currently
   `draft_limits_after_pilot`) with limits derived from the measured cost. Run `register.py`,
   then ask the user to approve the new bytes, by a new hash in `online-approval.json`. The
   grid at pilot limits would reserve about 1,336 CPU-hours, more than the grant, so the limits
   must come from the pilot.
5. Generate removed-rule examples from a full-length run on the cluster, not on the laptop, with
   `acs2-measure/examples/compaction_examples.rs`. Replace the short-run examples in
   `local/rule-compaction/documents/reguly-kompaktowania.md`.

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
- Smoke runs of the five online specifications ran for 600 interactions, so compaction never
  fired in them. The specifications are only known to be accepted by the binary; the pilot is
  the first real test.
- `compaction_examples.rs` has passed `cargo check` only. Clippy and the release gates have not
  run on it.
- In the example's A4 output, the same evidence sample is audited twice in a row, so rules the
  sample never touches all count as idle. That count is not a result about A4.
- The open questions listed in `docs/RULE_COMPACTION.md` still apply: compacting wrappers cannot
  resume from a checkpoint, and compaction wall time cannot be separated from `train_episode`.
