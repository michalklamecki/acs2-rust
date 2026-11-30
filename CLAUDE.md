# ACS2 Rust — instructions for agents

**Three lines of work share this repository. Establish which one you are on before
anything else**, because the cluster rules below belong to one of them:

| line | what it is | branch | its live state |
|---|---|---|---|
| **Rule compaction** | this fork's thesis: ACS2VCP with adaptive rule population compaction | `klamecki/adaptive-rule-compacting` | `RULE_COMPACTION_HANDOFF.md` (work in flight), `docs/RULE_COMPACTION.md` (thesis and plan) |
| **MPX scaling** | multiplexer sizes past the literature's 135 bits, on WCSS | `feature/mpx264` | `docs/AGENT_HANDOFF.md` |
| **Trajectory utility** | goal and experience selection, ACS2HER/TU | `feature/trajectory-utility` | `~/Desktop/acs2-notatki/tu-stan.md`, outside the checkout |

This repository is a fork. Rule compaction is its own thesis line. MPX scaling and
trajectory utility are the upstream author's lines; their branches, private notes, cluster
clones and run archives are not in this fork, and their procedures (`tools/sync_runs.sh`,
the k=264 chain) do not apply to rule compaction. If nobody told you which line you are
on, ask before touching anything.

`RULE_COMPACTION_HANDOFF.md` at the repository root is the live state of the rule compaction
line: what is running on the cluster, the user's decisions, the next steps and the cluster
traps. Read it first if you are on that line, and update it whenever that state changes.

`docs/AGENT_HANDOFF.md` is the live state of the MPX line: results, what is running on the
cluster, which claims were corrected, and how the user works. Read it first if you are on
that line; read §2, §7 and §11 anyway, because the invariants and the withdrawn claims bind
both. `docs/PROJECT_CONTEXT.md` says what the project is, `docs/ARCHITECTURE.md` how it is
built, `reports/MPX_final.md` the scientific narrative.

**Every document in this repository is written for an agent working on the code**, in
English. Personal study notes, one-off reports and anything written for the user rather
than for the work are kept outside the checkout. Do not add a document here that only a
human learner would read.

`AGENTS.md` is a symlink to this file, so Codex and Claude read the same rules. Edit
`CLAUDE.md` only; a tool that writes through `AGENTS.md` can replace the link with a copy
that then drifts.

## Sync the cluster runs — MPX line only, and do it without being asked

```bash
./tools/sync_runs.sh --commit
```

**At the start of every MPX session, and again after any cluster batch finishes.** It
commits to the current branch, so a session on another line must not run it.

A SLURM job writes only to `~/mpx_runs/` on the cluster, outside any checkout, and
nothing pulls it. Until this runs, every result exists in exactly one copy, on an
account whose grant expires 2027-07-24. This has already cost real data: 32 logs
lived only on the cluster, and five were committed as zero-byte stubs — worse than
missing, because the repo looked like it had them.

The script pulls, rebuilds `reports/mpx_{verdicts,trajectory,diagnostics}.csv` and
every `reports/MPX<k>_runs.md`, and lists the solved runs. A run the user remembers
solving that is absent from that list never left the cluster.

Do not skip it because a run is still going: partial trajectories are the live state
and are worth archiving.

## Gates — before any change to the core

```bash
cargo test --workspace --release          # 102 on feature/mpx264, 317 on feature/trajectory-utility
uv run --project tools python -B -m unittest discover -s tools -p 'test_*.py'  # 47 tests
cargo build --release --bin acs2-bench
./target/release/acs2-bench               # P9 maze: learning columns byte-identical
cargo clean --release -p acs2-core -p acs2-envs -p acs2-bench
cargo clippy --workspace --all-targets --release
```

Compare columns 1-7 of `reports/bench_rust.csv` against the committed version. The
last three are wall-clock and are expected to differ between machines; restore the
file afterwards so timing noise is not committed.

Clippy runs where `clippy.toml` exists. It forbids `HashMap`/`HashSet` and the float
functions Rust documents as non-deterministic. Clean first: cargo replays cached
diagnostics and does not treat `clippy.toml` as an input. The baseline is 22 warnings in
files older than `clippy.toml`; new code adds none.

**Defaults give the corrected behaviour.** pyalcs is the validation oracle, not the
definition of this implementation. Where pyalcs is wrong, the default here is right, and
pyalcs behaviour exists only as a mode that the validation tools select explicitly:
P8, P11, the maze-parity tests and `acs2-bench` (P9). Those stay byte-identical without
any change to how they are invoked. Truncated episodes bootstrap from the next state by
default (`acs2-agents/src/acs2/mod.rs`, `acs2-core/src/trial.rs`, `acs2-agents/src/acs2er/mod.rs`); terminated episodes bootstrap 0.
`TruncationMode::Pyalcs` explicitly preserves bootstrap 0 on truncation for validation.

Parameters are not behaviours. `Configuration` defaults stay as they are, because the
checkpoint identity embeds them, and every experiment states its parameters explicitly.

A default change in the shared core must meet two conditions:

- it is inert for the MPX line (show why) or agreed with that line;
- it leaves `Configuration`, `ReplaySample` and the checkpoint codec unchanged.

This replaces the older rule, "behind a flag whose default preserves current
behaviour", which `docs/AGENT_HANDOFF.md` §11 still quotes. The §2 P9 invariant is met
through the validation mode.

One-off reports — code reviews, fix summaries, handover notes for a single task — are
not committed. `reports/` holds measurements; a document *about* the repository is not
one, and this repository is public. Write them outside the checkout and hand the user
the file. The commits and the docs they corrected are the durable record.

## Standing rules

- Conversation in Polish. Code, comments, commits, docs and identifiers in English.
- No comments in code.
- Idiomatic Rust, SOLID, injected RNG, determinism from the seed.
- Commit and push after each completed group, to your own line's branch.
- Name new directories, files, modules and documentation sections by what they contain or
  measure, never by a work plan's phase numbers; phase labels belong in commit messages and in
  notes outside the checkout.
- Each new learning agent lives in its own module directory, with its variants inside it;
  mechanisms used by several agents stay in the shared crates.
- **An agent's own parameters belong in its own type, never in `Configuration`.**
  `checkpoint_identity` embeds the whole `Configuration` and a resume asserts on it, so a
  new field there invalidates every existing checkpoint and would end the running k=264
  chain. `ReplayConfiguration` in `acs2-agents/src/acs2er/replay.rs` is the pattern to copy;
  §5 of the handoff has the live identity string to compare against.
- **Only the MPX line submits to the cluster.** Do not submit, cancel or rebuild there on
  any other line — a rebuild reaches every pending segment that has not started yet.
  Another line runs on the cluster only after the user explicitly opens it to that line.
  It then works from its own clone, never rebuilds the MPX one, and checks the shared
  grant first.
- Experiments run on the cluster, never on the user's laptop — it overheats. Test
  gates locally are fine.
- **The cluster account is per user and lives in `.env`** (git-ignored; `.env.example`
  lists the keys): `WCSS_USER`, `WCSS_HOST`, `WCSS_SSH_KEY`, `WCSS_ACCOUNT`,
  `WCSS_GRANT_CPU_HOURS`. A login can hold several accounts, each with its own limit. Never hard-code a login, key path or grant size in a script;
  read them through `tools/cluster_env.sh` or `experiments/grid/cluster_account.py`.
  Logins and paths inside archived logs, registered protocols and the handoff are
  historical records and stay as they are.
- **Check the grant before submitting anything.** `sshare -U -u "$WCSS_USER" -A
  "$WCSS_ACCOUNT" -o RawUsage -n` gives CPU-seconds used against the grant of `WCSS_GRANT_CPU_HOURS`,
  and it is SLURM-enforced with `DenyOnLimit`: once spent, `sbatch` refuses. §5 of
  the handoff has the commands and the traps.
- Emails to the supervisor are Polish, plain, free of AI phrasing. **The user sends
  them, never an agent.**
- Ask the user only about scope: new experiment phases, cancelling jobs, anything
  going to the supervisor. Execution decisions inside an agreed phase are yours.
- The user keeps a private working log outside the checkout at
  `~/Desktop/acs2-notatki/kierunek.md`. Read it — several decisions that look arbitrary
  in the code were made there. Never copy from it into a tracked file, never recreate it
  inside the repository, and do not name its contents in anything committed.

## The failure mode this project keeps hitting

Reporting a mid-run reading as a ceiling. It has happened three times: the 0.75
plateau at k=70, the "seed 43 caps at 0.7481" claim, and "epsilon = 1 does nothing
for seed 42" — the last two in a single session. A knowledge value that has been
flat for 100 M trials is not converged; at k=135 one seed sat at exactly 0.0000 on a
coverage class until 404.5 M trials and then closed within 23 M.

Before writing that a run has plateaued, check how long the comparable run stayed
flat before it moved. §7 of the handoff lists every claim that had to be withdrawn.
