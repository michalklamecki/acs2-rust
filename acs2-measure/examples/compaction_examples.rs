use acs2_agents::acs2::Agent;
use acs2_agents::acs2er::replay::ReplayConfiguration;
use acs2_agents::acs2er::Agent as Acs2ErAgent;
use acs2_agents::acs2vcp::{Agent as VcpAgent, Preset as VcpPreset};
use acs2_agents::episodic_replay::evidence::StoredEvidence;
use acs2_core::compaction::{
    compact, compact_guarded, mature_subsumption, strided_indices, CompactionConfiguration,
    Decision, IdlePruningConfiguration, IdleTracker, MatureSubsumptionConfiguration,
    RemovalReason, ValueGuard, Verdict,
};
use acs2_core::representation::classifier::Classifier;
use acs2_core::representation::population::Population;
use acs2_core::representation::symbol::Symbol;
use acs2_core::support::config::Configuration;
use acs2_core::support::knowledge::Transition;
use acs2_core::support::rng::ChaChaRandomSource;
use acs2_core::trial::LearningAgent;
use acs2_envs::goal::maze::Coordinates;
use acs2_envs::maze::geometries::pyalcs::{MAZE4, MAZE6, MAZE7};
use acs2_measure::agents::vcp::VcpGoalAgent;
use acs2_measure::pair_protocol::{registered_configuration, MazePairDistributions, MazePairTask};
use acs2_measure::runner::{
    CoreAgent, GoalAgent, Preset, TrainingEnvironment, AGENT_STREAM, ENVIRONMENT_STREAM,
    POOL_STREAM,
};
use acs2_measure::task::Task;

const S: usize = 8;
const G: usize = 2;
const M: usize = 10;
const DIRECTIONS: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];

struct Options {
    task: String,
    agent: String,
    interactions: u64,
    seed: u64,
    limit: usize,
    evidence: usize,
    delta: f64,
    idle_audits: u32,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            task: "maze4".to_owned(),
            agent: "acs2er".to_owned(),
            interactions: 20_000,
            seed: 42,
            limit: 10,
            evidence: 1_000,
            delta: 0.05,
            idle_audits: 2,
        };
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let value = args.next().unwrap_or_else(|| panic!("{flag} needs a value"));
            match flag.as_str() {
                "--task" => options.task = value,
                "--agent" => options.agent = value,
                "--interactions" => options.interactions = value.parse().expect("interactions"),
                "--seed" => options.seed = value.parse().expect("seed"),
                "--limit" => options.limit = value.parse().expect("limit"),
                "--evidence" => options.evidence = value.parse().expect("evidence"),
                "--delta" => options.delta = value.parse().expect("delta"),
                "--idle-audits" => options.idle_audits = value.parse().expect("idle audits"),
                _ => panic!("unknown option {flag}"),
            }
        }
        options
    }
}

fn token_text(symbol: Symbol) -> String {
    match symbol {
        Symbol::Wildcard => "#".to_owned(),
        Symbol::Token(value) => char::from(value).to_string(),
    }
}

fn goal_text(symbol: Symbol) -> String {
    match symbol {
        Symbol::Wildcard => "#".to_owned(),
        Symbol::Token(value) => value.to_string(),
    }
}

fn pattern(symbols: impl Fn(usize) -> Symbol) -> String {
    let perception: String = (0..S).map(|index| token_text(symbols(index))).collect();
    let goal: Vec<String> = (S..M).map(|index| goal_text(symbols(index))).collect();
    format!("{perception} | ({})", goal.join(","))
}

fn rule_text(index: usize, rule: &Classifier<M>) -> String {
    let action = rule.action.map_or("-".to_owned(), |action| {
        format!("{action}={}", DIRECTIONS[action])
    });
    format!(
        "#{index}: C {} | A {action} | E {} | q={:.4} r={:.2} exp={} num={} marked={}",
        pattern(|position| rule.condition.get(position)),
        pattern(|position| rule.effect.get(position)),
        rule.q,
        rule.r,
        rule.exp,
        rule.num,
        if rule.mark.is_marked() { "yes" } else { "no" },
    )
}

fn print_header(options: &Options, config: &Configuration) {
    println!("# Compaction examples: {} on {}, seed {}, {} interactions", options.agent, options.task, options.seed, options.interactions);
    println!();
    println!("Perception of a rule has 10 attributes, written `PPPPPPPP | (row,col)`.");
    println!();
    println!("- Attributes 0-7 are the eight neighbours of the agent, clockwise from north: N, NE, E, SE, S, SW, W, NW. Each is `0` (free cell), `1` (wall) or `9` (reward cell).");
    println!("- Attributes 8-9 are the goal cell in the `coordinates` encoding: row and column, written as numbers. The goal is part of the perception.");
    println!("- `#` is a don't-care in a condition and \"no change\" in an effect.");
    println!("- Actions 0-7 are moves in the same directions as the neighbours: 0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW.");
    println!("- q is quality, r is reward estimate, exp is experience, num is numerosity. A rule is reliable when q > theta_r = {}; theta_exp = {}.", config.theta_r, config.theta_exp);
    println!("- `#i` is the index of the rule in the population; `replaced` names the rule that took over from the removed one.");
    println!();
}

fn describe_reason(reason: RemovalReason) -> String {
    match reason {
        RemovalReason::Subsumed { by } => format!("subsumed by #{by}"),
        RemovalReason::Idle { audits } => format!("idle for {audits} audits"),
        RemovalReason::LowQuality => "low quality".to_owned(),
        RemovalReason::Evicted => "evicted".to_owned(),
    }
}

fn print_removals(
    population: &Population<M>,
    verdicts: &[Verdict],
    limit: usize,
) {
    let removed: Vec<usize> = (0..verdicts.len())
        .filter(|&index| verdicts[index] != Verdict::Kept)
        .collect();
    println!("Population before: {} rules, removed: {}, after: {}.", population.len(), removed.len(), population.len() - removed.len());
    let mut by_subsumer: Vec<usize> = removed
        .iter()
        .copied()
        .filter(|&index| matches!(verdicts[index], Verdict::Removed(RemovalReason::Subsumed { .. })))
        .collect();
    let others: Vec<usize> = removed
        .iter()
        .copied()
        .filter(|index| !by_subsumer.contains(index))
        .collect();
    by_subsumer.extend(others);
    for &index in by_subsumer.iter().take(limit) {
        let Verdict::Removed(reason) = verdicts[index] else {
            continue;
        };
        println!();
        println!("    removed  {}", rule_text(index, population.get(index)));
        match reason {
            RemovalReason::Subsumed { by } => {
                println!("    replaced {}", rule_text(by, population.get(by)));
            }
            other => println!("    reason   {}", describe_reason(other)),
        }
    }
    println!();
}

fn section(title: &str, definition: &str) {
    println!("## {title}");
    println!();
    println!("{definition}");
    println!();
}

fn report(
    label: &str,
    population: &Population<M>,
    evidence: &[Transition<M>],
    config: &Configuration,
    options: &Options,
) {
    println!("# Population: {label}");
    println!();
    let limit = options.limit;
    let blind = compact(population.classifiers(), &CompactionConfiguration::from_learning(config));
    let verdicts: Vec<Verdict> = blind
        .decisions
        .iter()
        .map(|decision| match decision {
            Decision::Kept => Verdict::Kept,
            Decision::Subsumed { by } => Verdict::Removed(RemovalReason::Subsumed { by: *by }),
            Decision::Filtered(_) => Verdict::Kept,
        })
        .collect();
    section("CRACS, blind (literature)", "Removes R when another kept rule S has the same action and effect, includes the condition of R, is unmarked or has the same mark, and q(S) > theta_r or q(S) >= q(R). Values are not looked at.");
    print_removals(population, &verdicts, limit);

    let guarded = |delta: f64| compact_guarded(population.classifiers(), &CompactionConfiguration::from_learning(config), Some(ValueGuard::new(delta)));
    for delta in [0.0, options.delta] {
        section(
            &format!("A1, CRACS with the value guard, delta = {delta}"),
            "As blind CRACS, and additionally R that anticipates a change goes only to S that anticipates a change with q*r(S) >= q*r(R) - delta. Rules are resolved most general first.",
        );
        print_removals(population, &guarded(delta).decisions, limit);
    }

    let mature = MatureSubsumptionConfiguration::from_learning(config);
    for delta in [0.0, options.delta] {
        section(
            &format!("A2, mature subsumption with the value guard, delta = {delta}"),
            "Removes R when S satisfies the ACS2 insertion test (reliable, exp > theta_exp, unmarked, strictly more general, same action, equal effect) and the condition of S includes the condition of R; the value guard applies as in A1.",
        );
        let outcome = mature_subsumption(population.classifiers(), &mature, Some(ValueGuard::new(delta)));
        print_removals(population, &outcome.decisions, limit);
    }

    if evidence.is_empty() {
        println!("## A4, idle pruning");
        println!();
        println!("Skipped: this agent keeps no experience memory to audit against.");
        println!();
        return;
    }
    section(
        &format!("A4, idle pruning on {} memory transitions, {} consecutive audits", evidence.len(), options.idle_audits),
        "A rule is idle when on the sampled transitions it is not the best reliable anticipator of an action set, not a value carrier, not part of an action set without a reliable anticipator, and exp >= theta_exp. It is removed after the required number of consecutive idle audits (here the same population and evidence audited repeatedly).",
    );
    let idle = IdlePruningConfiguration::from_learning(config, options.idle_audits);
    let mut tracker = IdleTracker::<M>::new();
    let mut verdicts = vec![Verdict::Kept; population.len()];
    for _ in 0..options.idle_audits {
        let (outcome, next) = tracker.observe(population, evidence, &idle);
        verdicts = outcome.decisions;
        tracker = next;
    }
    print_removals(population, &verdicts, limit);
}

fn train<A: GoalAgent<S, G, M>>(
    agent: &mut A,
    task: &MazePairTask<Coordinates, G>,
    seed: u64,
    interactions: u64,
) {
    let environment = Task::<S, G, M>::environment(
        task,
        ChaChaRandomSource::from_seed_and_stream(seed, ENVIRONMENT_STREAM),
    );
    let mut env = TrainingEnvironment::<_, S, G, M>::new(
        task,
        environment,
        ChaChaRandomSource::from_seed_and_stream(seed, POOL_STREAM),
    );
    if let Some(goals) = Task::<S, G, M>::training_goals(task) {
        agent.register_training_goals(goals);
    }
    while env.steps < interactions {
        env.begin_episode();
        let time = env.steps;
        agent.train_episode(&mut env, time);
        env.end_episode();
    }
}

fn main() {
    let options = Options::parse();
    let geometry = match options.task.as_str() {
        "maze4" => &MAZE4,
        "maze6" => &MAZE6,
        "maze7" => &MAZE7,
        other => panic!("unsupported task {other}"),
    };
    let cap = u32::try_from(registered_configuration(&options.task)["cap"].as_u64().unwrap())
        .expect("cap");
    let distributions =
        MazePairDistributions::<Coordinates, G>::registered(&options.task, geometry, cap, "coordinates");
    let task = &distributions.training;
    let preset = Preset::thesis();
    let config = preset.config(8);
    let seed = options.seed;
    let agent_rng = ChaChaRandomSource::from_seed_and_stream(seed, AGENT_STREAM);
    print_header(&options, &config);
    let pick = |memory: Vec<Transition<M>>| -> Vec<Transition<M>> {
        let indices = strided_indices(memory.len(), options.evidence);
        indices.into_iter().map(|index| Transition::new(memory[index].p0, memory[index].action, memory[index].p1))
            .collect()
    };
    match options.agent.as_str() {
        "acs2" => {
            let mut agent = CoreAgent {
                agent: Agent::<M, _>::new(config.clone(), agent_rng)
                    .with_truncation_mode(preset.truncation),
                preset,
                replay: false,
                steps: 0,
                updates: 0,
            };
            train(&mut agent, task, seed, options.interactions);
            report("acs2", agent.agent.population(), &[], &config, &options);
        }
        "acs2er" => {
            let replay = ReplayConfiguration {
                buffer_size: preset.replay_capacity,
                min_samples: preset.replay_warmup,
                samples_number: preset.replay_updates_per_step,
            };
            let mut agent = CoreAgent {
                agent: Acs2ErAgent::<M, _>::new(config.clone(), replay, agent_rng)
                    .with_truncation_mode(preset.truncation),
                preset,
                replay: true,
                steps: 0,
                updates: 0,
            };
            train(&mut agent, task, seed, options.interactions);
            let memory = agent.agent.replay_memory();
            let transitions = (0..memory.len())
                .map(|index| {
                    let sample = memory.get(index);
                    Transition::new(sample.state, sample.action, sample.next_state)
                })
                .collect();
            report("acs2er", agent.agent.population(), &pick(transitions), &config, &options);
        }
        "acs2vcp_k2" => {
            let vcp = VcpPreset::PrioritizedTwo { temperature: 1 };
            let mut agent = VcpGoalAgent {
                agent: VcpAgent::<S, G, M, _, _, _>::seeded(
                    config.clone(),
                    acs2_measure::agents::episodic_configuration(preset),
                    vcp.parameters(),
                    seed,
                    AGENT_STREAM,
                ),
                preset: vcp,
                training_disagreement: Default::default(),
            };
            train(&mut agent, task, seed, options.interactions);
            let store = agent.agent.store();
            let indices = strided_indices(store.len(), options.evidence);
            let transitions = StoredEvidence::new(store).collect::<M>(&indices);
            for (head, state) in agent.agent.heads().iter().enumerate() {
                report(&format!("acs2vcp_k2 head {head}"), state.population(), &transitions, &config, &options);
            }
        }
        other => panic!("unsupported agent {other}; use acs2, acs2er or acs2vcp_k2"),
    }
}
