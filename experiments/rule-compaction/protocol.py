import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPECIFICATIONS = HERE / 'specifications'
PAIR_PROTOCOL = ROOT / 'experiments/maze-baselines/pair-protocol.json'
BASELINE_PLAN = ROOT / 'experiments/maze-baselines/grid-plan.json'
HINDSIGHT_PLAN = ROOT / 'experiments/her-variants/plan.json'
VALUE_CONSISTENCY_PLAN = ROOT / 'experiments/value-consistency/plan-draft.json'

PROTOCOL_ID = 'maze-pairs-v1'
TUNING_MAZES = ('mazema_c9_pairs', 'woods14_c18_pairs', 'maze4_c5_pairs')
EVALUATION_MAZES = ('maze4_c5_pairs', 'maze5_c8_pairs', 'maze6_c10_pairs', 'maze7_c10_pairs',
                    'woods14_c18_pairs', 'mazema_c9_pairs')
UNTOUCHED_BY_TUNING = ('maze5_c8_pairs', 'maze6_c10_pairs', 'maze7_c10_pairs')
TUNING_SEEDS = tuple(range(42, 47))
EVALUATION_SEEDS = tuple(range(42, 62))
INTERVENTION_SEEDS = tuple(range(42, 52))
TEMPERATURE = 24
PLAN_SHADOW_CPU_HOUR_EXPECTATION = 6
INTERVENTION_CPU_HOUR_ESTIMATE = 20

APPROVAL_DATE = '2026-11-19'
PILOT_SEEDS = (42,)
LIMIT_FACTOR = 2
LIMIT_MARGIN_MINUTES = 30
PARTITION = 'lem-cpu-normal'
CPU_MODEL = 'AMD EPYC 9554 64-Core Processor'
MEMORY_MIB = 1024
PILOT_CONCURRENCY = 21
GRID_CONCURRENCY = 35
FIRST_ROW_TIMEOUT_SECONDS = 60
JOB_NAME = 'rule-compaction-shadow'
ONLINE_JOB_NAME = 'rule-compaction-online'
ONLINE_MEASUREMENT = 'online_compaction'
ONLINE_PILOT_SEEDS = (42,)
ONLINE_GRID_SEEDS = tuple(range(42, 52))
ONLINE_TARGETS = (1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000, 2000000)
ONLINE_INTERVAL = 50_000
ONLINE_MAX_RECORDS = 1000
ONLINE_PILOT_CONCURRENCY = 27
ONLINE_MAXIMUM_BATCH_RUNS = 240
ONLINE_PILOT_COMMIT = 'd3b971f'
ONLINE_PILOT_ROOT = '~/compaction_runs/online-pilot'
ONLINE_PILOT_RUNS = 162
ONLINE_PILOT_CPU_HOURS = 6.24
ONLINE_LIMIT_FACTOR = 2
ONLINE_LIMIT_MARGIN_MINUTES = 5
ONLINE_GROUPS = (('acs2vcp_k4', ('acs2vcp_k4',)), ('acs2vcp_k2', ('acs2vcp_k2',)),
                 ('other', ('acs2', 'acs2er', 'acs2her', 'acs2vcp_k2_uniform', 'acs2vcp_k4_uniform')))
PILOT_MAX_CPU_MINUTES = {
    'maze4_c5_pairs': dict(acs2=0.34, acs2er=1.70, acs2her=1.75, acs2vcp_k2=3.45, acs2vcp_k4=7.28,
                           acs2vcp_k2_uniform=2.68, acs2vcp_k4_uniform=2.86),
    'maze5_c8_pairs': dict(acs2=0.73, acs2er=2.41, acs2her=2.92, acs2vcp_k2=7.28, acs2vcp_k4=13.81,
                           acs2vcp_k2_uniform=4.13, acs2vcp_k4_uniform=5.37),
    'maze6_c10_pairs': dict(acs2=0.79, acs2er=3.00, acs2her=3.93, acs2vcp_k2=8.73, acs2vcp_k4=15.64,
                            acs2vcp_k2_uniform=4.33, acs2vcp_k4_uniform=5.34),
    'maze7_c10_pairs': dict(acs2=0.73, acs2er=2.99, acs2her=3.99, acs2vcp_k2=7.91, acs2vcp_k4=16.53,
                            acs2vcp_k2_uniform=4.75, acs2vcp_k4_uniform=5.80),
    'mazema_c9_pairs': dict(acs2=0.13, acs2er=0.38, acs2her=0.64, acs2vcp_k2=1.08, acs2vcp_k4=2.11,
                            acs2vcp_k2_uniform=0.65, acs2vcp_k4_uniform=0.88),
    'woods14_c18_pairs': dict(acs2=0.24, acs2er=0.96, acs2her=1.00, acs2vcp_k2=2.27, acs2vcp_k4=4.83,
                              acs2vcp_k2_uniform=1.44, acs2vcp_k4_uniform=1.45),
}
ONLINE_GRID_CONCURRENCY = 40
ONLINE_PILOT_STAGE = 'completed'
ONLINE_GRID_STAGE = 'registered_pending_approval'
VCP_DIAGNOSTICS = 'evaluation_disagreement'
EVALUATION_MEASUREMENT = 'online_compaction_evaluation'
EVALUATION_JOB_NAME = 'rule-compaction-evaluation'
EVALUATION_BLOCKS = ('training', 'validation', 'test')
EVALUATION_PART_SEEDS = tuple(EVALUATION_SEEDS[index:index + 5] for index in range(0, len(EVALUATION_SEEDS), 5))
EVALUATION_CONCURRENCY = 40
EVALUATION_MAXIMUM_BATCH_RUNS = 40
ONLINE_GRID_ROOT = '~/compaction_runs/online-grid'
ONLINE_GRID_COMMIT = 'cde006c'
ONLINE_GRID_RUNS = 2040
ONLINE_GRID_CPU_HOURS = 76.36
GRID_MAX_CPU_MINUTES = {
    'maze4_c5_pairs': dict(acs2=0.54, acs2er=1.96, acs2her=2.15, acs2vcp_k2=5.43, acs2vcp_k4=8.91, acs2vcp_k2_uniform=3.44, acs2vcp_k4_uniform=3.33),
    'maze5_c8_pairs': dict(acs2=0.76, acs2er=3.25, acs2her=3.78, acs2vcp_k2=8.21, acs2vcp_k4=14.46, acs2vcp_k2_uniform=5.22, acs2vcp_k4_uniform=5.74),
    'maze6_c10_pairs': dict(acs2=0.90, acs2er=3.72, acs2her=4.45, acs2vcp_k2=8.88, acs2vcp_k4=16.19, acs2vcp_k2_uniform=5.32, acs2vcp_k4_uniform=5.93),
    'maze7_c10_pairs': dict(acs2=0.97, acs2er=4.12, acs2her=4.41, acs2vcp_k2=9.99, acs2vcp_k4=17.26, acs2vcp_k2_uniform=5.22, acs2vcp_k4_uniform=6.84),
    'mazema_c9_pairs': dict(acs2=0.13, acs2er=0.54, acs2her=0.66, acs2vcp_k2=1.20, acs2vcp_k4=2.20, acs2vcp_k2_uniform=0.78, acs2vcp_k4_uniform=0.89),
    'woods14_c18_pairs': dict(acs2=0.27, acs2er=1.11, acs2her=1.26, acs2vcp_k2=2.38, acs2vcp_k4=5.02, acs2vcp_k2_uniform=1.47, acs2vcp_k4_uniform=1.54),
}

RELIABILITY_MEASUREMENT = 'reliability_threshold'
RELIABILITY_JOB_NAME = 'rule-compaction-reliability'
RELIABILITY_MAZES = ('maze4_c5_pairs', 'woods14_c18_pairs')
RELIABILITY_SEEDS = ONLINE_GRID_SEEDS
RELIABILITY_ARMS = (('mature_subsumption', True, (0.5,)), ('mature_subsumption', False, (0.9, 0.5)),
                    ('quality_subsumption', True, (0.5, 0.1)), ('quality_subsumption', False, (0.9, 0.7, 0.5, 0.1)))
RELIABILITY_CONCURRENCY = 40
RELIABILITY_MAXIMUM_BATCH_RUNS = 90

EXPERIMENT_DIRECTORY = 'experiments/rule-compaction'
SHADOW_WITH_EVIDENCE = EXPERIMENT_DIRECTORY + '/specifications/shadow_all_operators.json'
SHADOW_WITHOUT_EVIDENCE = EXPERIMENT_DIRECTORY + '/specifications/shadow_without_evidence.json'
ONCE_BASE = 'mature_subsumption_exact_once.json'
INTERVENTION_POINTS = {'early': 50_000, 'middle': 500_000, 'late': 1_500_000}

SHADOW_ARMS = (
    dict(run_name='acs2', family='acs2', specification=SHADOW_WITHOUT_EVIDENCE, heads=1, control_of=None),
    dict(run_name='acs2er', family='acs2er', specification=SHADOW_WITH_EVIDENCE, heads=1, control_of=None),
    dict(run_name='acs2her', family='acs2her', specification=SHADOW_WITH_EVIDENCE, heads=1, control_of=None),
    dict(run_name='acs2vcp_k2', family='acs2vcp', specification=SHADOW_WITH_EVIDENCE, heads=2,
         temperature=TEMPERATURE, control_of=None),
    dict(run_name='acs2vcp_k4', family='acs2vcp', specification=SHADOW_WITH_EVIDENCE, heads=4,
         temperature=TEMPERATURE, control_of=None),
    dict(run_name='acs2vcp_k2_uniform', family='acs2vcp', specification=SHADOW_WITH_EVIDENCE, heads=2,
         temperature=0, control_of='acs2vcp_k2'),
    dict(run_name='acs2vcp_k4_uniform', family='acs2vcp', specification=SHADOW_WITH_EVIDENCE, heads=4,
         temperature=0, control_of='acs2vcp_k4'),
)

COMPACTING_RUN_NAMES = tuple(arm['run_name'] + '_compacting' for arm in SHADOW_ARMS)

SUCCESS_MEASURES = dict(
    cost='Classifier perception tests in training plus compaction work in the same unit; deterministic and independent of hardware. Wall time, memory and the area under the population-size curve are reported separately.',
    quality='Knowledge and held-out success, as the mean over the registered checkpoints and as the final point, plus the value diagnostics.',
    helps=dict(
        minimum_matching_test_reduction=0.30,
        maximum_knowledge_loss=0.01,
        maximum_held_out_success_loss=0.01,
        reference='the same agent without compaction on the same seeds',
        mazes='mazes not used for tuning',
    ),
    frozen='before any learning run of this line; changing a value after results requires a new registration',
)

UNEXPRESSED_ARMS = dict(
    comparators='A7: GA enabled and a small u_max',
    reason='acs2-measure builds every agent from one fixed thesis preset and has no option for do_ga or u_max, so these arms cannot be run without adding command-line surface.',
    status='not registered; a decision to add the options is a separate scope change',
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_of_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(value):
    return json.dumps(value, indent=2) + '\n'


def specification_path(relative):
    return ROOT / relative


def intervention_name(point, evidence):
    return f'single_reduction_{point}' + ('' if evidence else '_without_evidence') + '.json'


def intervention_specification(point, evidence):
    base = load(SPECIFICATIONS / ONCE_BASE)
    base['trigger']['at_interaction'] = INTERVENTION_POINTS[point]
    if not evidence:
        base['audit'] = {'policy': 'skip'}
        base['evidence_sample'] = 0
    return base


def intervention_specifications():
    return {intervention_name(point, evidence): intervention_specification(point, evidence)
            for point in INTERVENTION_POINTS for evidence in (True, False)}


def maze_configurations(ids, evaluation_blocks):
    registered = {entry['id'] for entry in load(PAIR_PROTOCOL)['configurations']}
    plan = {entry['id']: entry for entry in load(BASELINE_PLAN)['configurations']}
    keys = ('id', 'task', 'cap', 'pool', 'row_pool', 'encoding', 'row_schema', 'protocol',
            'knowledge_transition_goal_pairs', 'budget_steps', 'targets')
    result = []
    for identifier in ids:
        if identifier not in registered or identifier not in plan:
            raise ValueError('maze is not in the registered pair protocol: ' + identifier)
        result.append(dict({key: plan[identifier][key] for key in keys}, evaluation_blocks=evaluation_blocks))
    return result


def archived_limit_minutes(mazes=TUNING_MAZES):
    baseline = {entry['id']: entry['limits_minutes'] for entry in load(BASELINE_PLAN)['configurations']}
    hindsight = {entry['id']: entry['limits_minutes'] for entry in load(HINDSIGHT_PLAN)['configurations']}
    ensemble = {entry['id']: entry['limits_minutes'] for entry in load(VALUE_CONSISTENCY_PLAN)['configurations']}
    table = {}
    for identifier in mazes:
        limits = {name: baseline[identifier][name] for name in ('acs2', 'acs2er')}
        limits['acs2her'] = hindsight[identifier]['her_full']
        limits.update({name: ensemble[identifier][name] for name in
                       ('acs2vcp_k2', 'acs2vcp_k4', 'acs2vcp_k2_uniform', 'acs2vcp_k4_uniform')})
        table[identifier] = {arm['run_name']: limits[arm['run_name']] for arm in SHADOW_ARMS}
    return table


def shadow_limit_minutes(archived):
    return max(LIMIT_FACTOR * archived, archived + LIMIT_MARGIN_MINUTES)


def registered_limit_minutes(mazes=TUNING_MAZES):
    return {identifier: {name: shadow_limit_minutes(minutes) for name, minutes in arms.items()}
            for identifier, arms in archived_limit_minutes(mazes).items()}


def array_limit_minutes(limits):
    return {identifier: max(arms.values()) for identifier, arms in limits.items()}


def hard_reservation_minutes(limits):
    array = array_limit_minutes(limits)
    arms = len(SHADOW_ARMS)
    pilot = len(PILOT_SEEDS) * arms * len(array) * max(array.values())
    grid = len(TUNING_SEEDS) * arms * sum(array.values())
    return dict(array=array, pilot=pilot, grid=grid)


def cpu_hour_ceiling(limits):
    reservation = hard_reservation_minutes(limits)
    return -(-(reservation['pilot'] + reservation['grid']) // 60)


def shadow_cost():
    limits = archived_limit_minutes()
    registered = registered_limit_minutes()
    reservation = hard_reservation_minutes(registered)
    per_seed_minutes = sum(sum(arm.values()) for arm in limits.values())
    return dict(
        plan_cpu_hour_expectation=PLAN_SHADOW_CPU_HOUR_EXPECTATION,
        cpu_hour_ceiling=cpu_hour_ceiling(registered),
        ceiling_origin='sum of the registered hard limits of the pilot and the grid, rounded up to whole CPU-hours; the user approved a ceiling above the plan expectation on ' + APPROVAL_DATE,
        limit_rule=f'registered limit = max({LIMIT_FACTOR} x archived limit, archived limit + {LIMIT_MARGIN_MINUTES} minutes); shadow overhead is unknown, a timeout wastes a run and the reservation is cheap against the grant',
        archived_limit_minutes=limits,
        array_limit_minutes=reservation['array'],
        pilot_hard_reservation_minutes=reservation['pilot'],
        grid_hard_reservation_minutes=reservation['grid'],
        pilot_hard_reservation_cpu_seconds=reservation['pilot'] * 60,
        hard_reservation_arithmetic='An array element is reserved at the largest limit of its array. Pilot: one array of 21 runs at the largest limit of any maze. Grid: one array of 35 runs per maze at that maze limit. The grid manifest carries the whole pilot reservation as its pilot allocation, so pilot plus grid never exceed the ceiling.',
        archived_limit_minutes_per_seed=per_seed_minutes,
        archived_hard_limit_cpu_hours_for_all_seeds_without_shadow=per_seed_minutes * len(TUNING_SEEDS) / 60,
        archived_hard_limit_cpu_hours_for_the_pilot_without_shadow=per_seed_minutes / 60,
        limit_source='hard limits of the archived registrations of the same agents on the same mazes: maze-baselines/grid-plan.json, her-variants/plan.json (her_full), value-consistency/plan-draft.json',
        accounting_note='experiments/grid charges every array element at its hard limit against the phase limit, so the sum of the limits, not the expected usage, must fit the approved limit. The archived limits exclude shadow overhead; the registered limits carry the margin for it.',
        decision_after_pilot='The limits and the ceiling are registered and approved. The pilot reports the measured cost beside them; changing a limit, a seed or an arm afterwards needs a new registration and a new approval, and nothing is reduced silently.',
    )


def shadow_execution(cost):
    return dict(
        partition=PARTITION,
        cpu_model=CPU_MODEL,
        memory_mib=MEMORY_MIB,
        memory_note='512 MiB in the archived registrations; doubled because the shadow keeps copies of every head population and an evidence sample',
        job_name=JOB_NAME,
        first_row_timeout_seconds=FIRST_ROW_TIMEOUT_SECONDS,
        pilot=dict(stage='authorized_cost_pilot', seeds=list(PILOT_SEEDS), concurrency=PILOT_CONCURRENCY,
                   runs=len(SHADOW_ARMS) * len(TUNING_MAZES), pilot_allocation_cpu_seconds=0),
        grid=dict(stage='approved_grid', seeds=list(TUNING_SEEDS), concurrency=GRID_CONCURRENCY,
                  runs=len(SHADOW_ARMS) * len(TUNING_MAZES) * len(TUNING_SEEDS),
                  runs_per_array=len(SHADOW_ARMS) * len(TUNING_SEEDS),
                  pilot_allocation_cpu_seconds=cost['pilot_hard_reservation_cpu_seconds'],
                  seed_42='run again in the grid so the grid is one self-contained set; its learning fields must equal the pilot rows'),
        phase_cpu_hour_limit=cost['cpu_hour_ceiling'],
    )


def shadow_protocol():
    arms = []
    settings = {}
    for arm in SHADOW_ARMS:
        entry = dict(run_name=arm['run_name'], family=arm['family'], heads=arm['heads'],
                     control_of=arm['control_of'], shadow_specification=arm['specification'],
                     shadow_specification_sha256=sha256(specification_path(arm['specification'])))
        setting = dict(compaction_shadow=arm['specification'],
                       compaction_shadow_sha256=entry['shadow_specification_sha256'])
        if arm.get('temperature'):
            entry['temperature'] = arm['temperature']
            setting['temperature'] = arm['temperature']
        arms.append(entry)
        settings[arm['run_name']] = setting
    configurations = maze_configurations(TUNING_MAZES, ['validation'])
    limits = registered_limit_minutes()
    for configuration in configurations:
        configuration['agent_settings'] = settings
        configuration['limits_minutes'] = limits[configuration['id']]
        configuration['vcp_diagnostics'] = VCP_DIAGNOSTICS
    cost = shadow_cost()
    return dict(
        schema=1,
        stage='approved_pilot_then_grid',
        approved=True,
        approval=dict(
            record='approval.json',
            confirmed_on=APPROVAL_DATE,
            scope='shadow measurement: the seed-42 cost pilot and then the full grid of seeds 42-46, at the registered limits',
            cpu_hour_ceiling=cost['cpu_hour_ceiling'],
            plan_cpu_hour_expectation=PLAN_SHADOW_CPU_HOUR_EXPECTATION,
            note='The user allowed a budget above the plan expectation; the record carries the hash of this file.',
        ),
        experiment='rule-compaction',
        measurement='shadow_compaction',
        purpose='Measure what each operator would remove from the populations of unchanged learning runs, and what that would do to coverage, values and greedy actions, at every registered checkpoint. Nothing is applied.',
        protocol=PROTOCOL_ID,
        pair_protocol_sha256=sha256(PAIR_PROTOCOL),
        split=dict(
            tuning=dict(mazes=list(TUNING_MAZES), block='validation', seeds=list(TUNING_SEEDS)),
            evaluation=dict(mazes=list(EVALUATION_MAZES), block='test', seeds=list(EVALUATION_SEEDS),
                            claims_only_on=list(UNTOUCHED_BY_TUNING)),
            this_measurement='tuning',
        ),
        success_measures=SUCCESS_MEASURES,
        seeds=list(TUNING_SEEDS),
        arms=arms,
        unexpressed_arms=UNEXPRESSED_ARMS,
        command_template='acs2-measure --task TASK --cap CAP --pool full --encoding coordinates --protocol maze-pairs-v1 --evaluation-blocks validation --agents RUN_NAME [--vcp-temperature 24] --compaction-shadow SPECIFICATION --seeds SEED --targets TARGETS --out OUT',
        learning_unchanged='Shadow runs on copies with strided evidence and draws no random numbers, so every learning field of a row equals the same run without the shadow report.',
        configurations=configurations,
        cost=cost,
        execution=shadow_execution(cost),
        cost_pilot=dict(
            mandatory=True,
            seed=42,
            runs=len(SHADOW_ARMS) * len(TUNING_MAZES),
            rule='Run every arm on every tuning maze at the registered budgets with seed 42 before the grid. Record allocation CPU, process CPU, wall time and the population-size area per run, and report them beside the registered limits. The user approved the grid together with the pilot, so the grid follows when the pilot completes cleanly.',
            stopped_attempts='A pilot attempt that stops before completing is rerun into a new result root. Only the completed attempt is charged to the grid as its pilot allocation; a stopped attempt is charged by the CPU time it consumed, which the rounding margin between the summed hard reservations and the ceiling must cover. If it consumed more than that margin, the ceiling is re-registered and re-approved.',
            identity='Where verified archived rows of the same agent exist, the seed-42 learning fields must reproduce them bit for bit.',
        ),
        before_cluster_use=[
            'Approved by the user on ' + APPROVAL_DATE + ' (approval.json); the approval record must carry the hash of this file.',
            'Check the grant: sshare -U -u "$WCSS_USER" -A "$WCSS_ACCOUNT" -o RawUsage -n against WCSS_GRANT_CPU_HOURS, plus the queue commitment.',
            'Done: experiments/rule-compaction/execution.py derives the pilot and grid manifests, grid_authorization.py dispatches to it, and collect.py passes agent_settings.compaction_shadow to --compaction-shadow after verifying its SHA-256.',
            'Build the musl binary once in a dedicated clone at a pinned clean commit; never rebuild it on the cluster.',
            'Submit the seed-42 pilot, wait for all 21 runs, check them and report the measured cost.',
            'Submit the grid only after the pilot completed without a STOP or a timeout; a limit that was hit means a new registration.',
        ],
    )


def intervention_draft():
    names = {point: {evidence: 'specifications/' + intervention_name(point, evidence) for evidence in (True, False)}
             for point in INTERVENTION_POINTS}
    specifications = {}
    for point, variants in names.items():
        specifications[point] = dict(
            interaction=INTERVENTION_POINTS[point],
            with_evidence=variants[True],
            with_evidence_sha256=sha256_of_text(dump(intervention_specification(point, True))),
            without_evidence=variants[False],
            without_evidence_sha256=sha256_of_text(dump(intervention_specification(point, False))),
        )
    configurations = maze_configurations(TUNING_MAZES, ['validation'])
    return dict(
        schema=1,
        stage='draft_not_approved',
        approved=False,
        experiment='rule-compaction',
        measurement='single_reduction',
        not_approved='This is a draft. It must not be submitted, pilot included. The operators, the agents and the intervention points are placeholders until the shadow measurement has been analysed and its gate has chosen at most three operators.',
        purpose='Apply one reduction early, in the middle or late in learning, then let learning continue unchanged. Measure regrowth of the population, the share of removed rules that return, the recovery of knowledge and success, and the matching tests saved.',
        protocol=PROTOCOL_ID,
        pair_protocol_sha256=sha256(PAIR_PROTOCOL),
        split=dict(tuning=dict(mazes=list(TUNING_MAZES), block='validation')),
        seeds=list(INTERVENTION_SEEDS),
        seeds_rule='At least ten seeds. After a reduction the trajectories diverge, because action selection draws randomness in proportion to the number of matching rules, so the comparison is statistical.',
        operator='mature_subsumption exact (guarded, tolerance 0) as the base specification mature_subsumption_exact_once.json; the operator set is revisited after the shadow gate',
        interventions=specifications,
        candidate_agents=list(COMPACTING_RUN_NAMES),
        agents_rule='Narrowed by the shadow gate; ACS2 uses the without-evidence specifications.',
        agent_settings={name: ({'temperature': TEMPERATURE} if name.startswith('acs2vcp') and 'uniform' not in name else {})
                        for name in COMPACTING_RUN_NAMES},
        configurations=configurations,
        runs_per_agent=len(TUNING_MAZES) * len(INTERVENTION_POINTS) * len(INTERVENTION_SEEDS),
        controls=dict(
            reference='the same agent without compaction on the same seeds and mazes',
            reuse='Shadow runs leave learning unchanged, so seeds 42-46 of the shadow measurement are valid controls once their identity is verified; seeds 47-51 need new plain runs.',
        ),
        measures=['population size after the reduction and its regrowth',
                  'share of removed rules that are recreated (removal ledger restoration)',
                  'knowledge and held-out success against the control at every checkpoint',
                  'matching tests saved, net of compaction work'],
        gate='A lasting net saving without a delay in learning, and a map of the moments at which a reduction hurts.',
        budget=dict(plan_estimate_cpu_hours=INTERVENTION_CPU_HOUR_ESTIMATE,
                    status='estimate from the plan, not a forecast; a forecast comes from the pilot of the approved agent set'),
        before_cluster_use=['Analyse the shadow measurement and apply its gate.',
                            'Replace the placeholders, register the final agent set, operators and points, and have the user approve the registration.',
                            'Run the seed-42 cost pilot first; check the grant before every submission.'],
    )


ONLINE_METHODS = {
    'none': None,
    'cracs_blind': dict(operators=[dict(kind='cracs_subsumption', guarded=False)], idle_audits=1),
    'cracs_guarded': dict(operators=[dict(kind='cracs_subsumption', guarded=True)], idle_audits=1),
    'mature_subsumption': dict(operators=[dict(kind='mature_subsumption', guarded=True)], idle_audits=1),
    'mature_subsumption_idle': dict(operators=[dict(kind='mature_subsumption', guarded=True),
                                               dict(kind='idle_pruning', min_experience=5)], idle_audits=3),
}
ONLINE_WITHOUT_MEMORY = ('acs2',)


def online_applies(method, run_name):
    return not (run_name in ONLINE_WITHOUT_MEMORY and method == 'mature_subsumption_idle')


def online_run_name(method, run_name):
    return run_name if method == 'none' else run_name + '_compacting'


def online_specification_name(method, evidence):
    return f'online_{method}_periodic' + ('' if evidence else '_without_evidence') + '.json'


def online_specification(method, evidence, methods=ONLINE_METHODS):
    method_values = methods[method]
    thresholds = dict(max_coverage_loss=0.0, max_no_change_coverage_loss=0.0, max_value_change=0.0,
                      max_greedy_change_fraction=0.0)
    return dict(
        mode='apply',
        clock='per_head',
        theta_r=method_values.get('theta_r', 0.9),
        operators=method_values['operators'],
        trigger=dict(kind='periodic', every_interactions=ONLINE_INTERVAL),
        strength=dict(value_tolerance=0.0, maturity_experience=20, idle_audits=method_values['idle_audits']),
        strength_bounds=None,
        feedback=None,
        phase_modulation=None,
        audit=dict(policy='observe', **thresholds) if evidence else dict(policy='skip'),
        evidence_sample=2000 if evidence else 0,
        census=True,
        acceptance_limits=None,
        disagreement_probe=None,
        max_records_per_row=ONLINE_MAX_RECORDS,
    )


def online_specifications(methods=ONLINE_METHODS):
    return {online_specification_name(method, evidence): online_specification(method, evidence, methods)
            for method in methods if method != 'none' for evidence in (True, False)
            if evidence or method != 'mature_subsumption_idle'}


def online_arms(methods=ONLINE_METHODS):
    arms = []
    for method in methods:
        for arm in SHADOW_ARMS:
            if not online_applies(method, arm['run_name']):
                continue
            entry = dict(method=method, run_name=online_run_name(method, arm['run_name']),
                         agent=arm['run_name'], family=arm['family'], heads=arm['heads'],
                         control_of=arm['control_of'])
            if method != 'none':
                name = online_specification_name(method, arm['run_name'] not in ONLINE_WITHOUT_MEMORY)
                entry['specification'] = EXPERIMENT_DIRECTORY + '/specifications/' + name
                entry['specification_sha256'] = sha256_of_text(dump(online_specifications(methods)[name]))
            if arm.get('temperature'):
                entry['temperature'] = arm['temperature']
            arms.append(entry)
    return arms


def online_targets(budget):
    targets = list(ONLINE_TARGETS)
    if budget > targets[-1]:
        targets.append(budget)
    if targets[-1] != budget:
        raise ValueError('the online targets must end at the registered budget')
    return targets


def online_limit_minutes(pilot_max):
    return math.ceil(round(max(ONLINE_LIMIT_FACTOR * pilot_max, pilot_max + ONLINE_LIMIT_MARGIN_MINUTES), 6))


def online_limits(measured=PILOT_MAX_CPU_MINUTES):
    return {maze: {agent: online_limit_minutes(value) for agent, value in agents.items()}
            for maze, agents in measured.items()}


def online_configurations(limits, blocks=('validation',), groups=ONLINE_GROUPS, methods=ONLINE_METHODS,
                          mazes=EVALUATION_MAZES):
    arms = online_arms(methods)
    result = []
    for maze in maze_configurations(mazes, list(blocks)):
        for group, members in groups:
            for method in methods:
                chosen = [arm for arm in arms if arm['method'] == method and arm['agent'] in members]
                if not chosen:
                    continue
                settings = {}
                for arm in chosen:
                    setting = {}
                    if method != 'none':
                        setting = dict(compaction=arm['specification'], compaction_sha256=arm['specification_sha256'])
                    if arm.get('temperature'):
                        setting['temperature'] = arm['temperature']
                    settings[arm['run_name']] = setting
                configuration = dict(maze, id=f"{maze['id']}_{method}_{group}", registered_id=maze['id'],
                                     batch_group=f"{maze['id']}_{group}", row_arm=method,
                                     agents=[arm['run_name'] for arm in chosen],
                                     targets=online_targets(maze['budget_steps']))
                configuration['agent_settings'] = settings
                configuration['limits_minutes'] = {arm['run_name']: limits[maze['id']][arm['agent']] for arm in chosen}
                configuration['vcp_diagnostics'] = VCP_DIAGNOSTICS
                result.append(configuration)
    return result


def online_array_limits(configurations):
    limits = {}
    for configuration in configurations:
        group = configuration['batch_group']
        limits[group] = max(limits.get(group, 0), max(configuration['limits_minutes'].values()))
    return limits


def online_runs_per_array(configurations, seeds):
    runs = {}
    for configuration in configurations:
        group = configuration['batch_group']
        runs[group] = runs.get(group, 0) + len(configuration['agents']) * len(seeds)
    return runs


def online_cost(configurations):
    array = online_array_limits(configurations)
    runs = online_runs_per_array(configurations, ONLINE_GRID_SEEDS)
    minutes = sum(runs[group] * limit for group, limit in array.items())
    grid_runs = sum(runs.values())
    expected = round(ONLINE_PILOT_CPU_HOURS * grid_runs / ONLINE_PILOT_RUNS, 1)
    return dict(
        limit_rule=f'limit_minutes(maze, agent) = ceil(max({ONLINE_LIMIT_FACTOR} x pilot_max, pilot_max + {ONLINE_LIMIT_MARGIN_MINUTES})) from the measured pilot CPU minutes, applied to every arm of that agent; a compacting run name takes the limit of its plain agent',
        limit_source='seed-42 online pilot, user plus system CPU minutes of each run (completion.json), the maximum over the pilot arms, per maze and plain agent, rounded to two decimals',
        pilot_max_cpu_minutes=PILOT_MAX_CPU_MINUTES,
        limit_minutes=online_limits(),
        array_limit_minutes=array,
        runs_per_array=runs,
        grid_runs=grid_runs,
        hard_reservation_minutes=minutes,
        hard_reservation_cpu_seconds=minutes * 60,
        hard_reservation_cpu_hours=round(minutes / 60, 2),
        cpu_hour_ceiling=-(-minutes // 60),
        hard_reservation_arithmetic='An array element is reserved at the largest limit of its array. One array per maze and cost class (acs2vcp_k4, acs2vcp_k2, other) holds every arm of those agents for ten seeds; the reservation is runs per array x the array limit, summed over arrays. The pilot is already in the grant usage, so the grid carries no pilot allocation.',
        expected_cpu_hours=expected,
        expected_cpu_hours_note=f'information only: the pilot used {ONLINE_PILOT_CPU_HOURS} CPU-hours for {ONLINE_PILOT_RUNS} runs, scaled to {grid_runs} runs',
    )


def online_execution(cost):
    return dict(
        partition=PARTITION,
        cpu_model=CPU_MODEL,
        memory_mib=MEMORY_MIB,
        job_name=ONLINE_JOB_NAME,
        first_row_timeout_seconds=FIRST_ROW_TIMEOUT_SECONDS,
        batch_by='group',
        pilot=dict(stage=ONLINE_PILOT_STAGE, seeds=list(ONLINE_PILOT_SEEDS), runs=ONLINE_PILOT_RUNS,
                   methods=[method for method in ONLINE_METHODS if method != 'cracs_guarded'],
                   result_root=ONLINE_PILOT_ROOT, commit=ONLINE_PILOT_COMMIT,
                   readings='RULE_COMPACTION_HANDOFF.md'),
        grid=dict(stage=ONLINE_GRID_STAGE, seeds=list(ONLINE_GRID_SEEDS), concurrency=ONLINE_GRID_CONCURRENCY,
                  runs=cost['grid_runs'], maximum_batch_runs=ONLINE_MAXIMUM_BATCH_RUNS,
                  pilot_allocation_cpu_seconds=0, phase_cpu_hour_limit=cost['cpu_hour_ceiling']),
    )


def online_protocol():
    arms = online_arms()
    configurations = online_configurations(online_limits())
    cost = online_cost(configurations)
    return dict(
        schema=1,
        stage='registered_pending_approval',
        approved=False,
        approval=dict(record='online-approval.json',
                      note='The user approves this file by hash in online-approval.json; execution.py refuses to print or derive the online manifests without a matching record. The seed-42 pilot is completed; the ten-seed grid is approved against its own ceiling.'),
        experiment='rule-compaction',
        measurement=ONLINE_MEASUREMENT,
        purpose='Apply compaction during learning, on a fixed periodic trigger, with the literature CRACS subsumption (blind and guarded) and two mature-subsumption variants, and compare each against the same agent without compaction on the same seeds: population size, matching cost including compaction work, knowledge and held-out success along the whole learning curve.',
        protocol=PROTOCOL_ID,
        pair_protocol_sha256=sha256(PAIR_PROTOCOL),
        split=dict(mazes=list(EVALUATION_MAZES), block='validation',
                   test_block='untouched; kept for the final claims',
                   pilot_seeds=list(ONLINE_PILOT_SEEDS), grid_seeds=list(ONLINE_GRID_SEEDS)),
        success_measures=SUCCESS_MEASURES,
        trigger=dict(kind='periodic', every_interactions=ONLINE_INTERVAL, clock='per_head',
                     note='the same trigger for every compacting arm; value_tolerance 0, maturity_experience 20, theta_r 0.9'),
        arms=arms,
        methods=dict(
            none='the plain run name without a compaction flag; the reference, including the baseline ACS2VCP',
            cracs_blind='CRACS subsumption without a guard, the literature method applied online',
            cracs_guarded='A1: CRACS subsumption with the value guard; added in the grid, not in the pilot',
            mature_subsumption='guarded subsumption of mature rules, exact values',
            mature_subsumption_idle='guarded mature subsumption followed by idle pruning (min_experience 5, three idle audits); not for plain ACS2, which keeps no memory',
        ),
        row_labels='Each configuration carries its method as row_arm, so every row has an arm label; configuration ids are the maze id and the method.',
        audit_note='The audit observes with all thresholds at zero: it records the effect and never rejects a reduction. Plain ACS2 keeps no memory and runs the without_evidence specifications (audit skipped, evidence sample 0).',
        command_template='acs2-measure --task TASK --cap CAP --pool full --encoding coordinates --protocol maze-pairs-v1 --evaluation-blocks validation --agents RUN_NAME [--vcp-temperature 24] [--compaction SPECIFICATION] --seeds SEED --targets TARGETS --out OUT',
        configurations=configurations,
        cost=cost,
        execution=online_execution(cost),
        before_cluster_use=[
            'The user approves this registration (online-approval.json carrying its SHA-256 and the grid ceiling).',
            'Check the grant: sshare -U -u "$WCSS_USER" -A "$WCSS_ACCOUNT" -o RawUsage -n against WCSS_GRANT_CPU_HOURS, plus the queue commitment; used plus queued reservations plus the grid reservation must fit the grant.',
            'Submit the ten-seed grid, 18 chained arrays (six mazes x three cost classes), from this line\'s own clone.',
        ],
    )


def evaluation_groups():
    return tuple((arm['run_name'], (arm['run_name'],)) for arm in SHADOW_ARMS)


def evaluation_cost(configurations):
    array = online_array_limits(configurations)
    runs = online_runs_per_array(configurations, EVALUATION_PART_SEEDS[0])
    minutes = sum(runs[group] * limit for group, limit in array.items())
    part_runs = sum(runs.values())
    total_runs = part_runs * len(EVALUATION_PART_SEEDS)
    return dict(
        limit_rule=f'limit_minutes(maze, agent) = ceil(max({ONLINE_LIMIT_FACTOR} x grid_max, grid_max + {ONLINE_LIMIT_MARGIN_MINUTES})), the online rule applied to the ten-seed grid instead of the one-seed pilot',
        limit_source=f'online grid at {ONLINE_GRID_COMMIT}, user plus system CPU minutes of each run (completion.json), the maximum over its ten seeds and five arms, per maze and plain agent, rounded to two decimals; evaluation takes about 0.2% of a run, so evaluating all three blocks instead of one leaves it unchanged',
        grid_max_cpu_minutes=GRID_MAX_CPU_MINUTES,
        limit_minutes=online_limits(GRID_MAX_CPU_MINUTES),
        array_limit_minutes=array,
        runs_per_array_per_part=runs,
        parts=len(EVALUATION_PART_SEEDS),
        part_runs=part_runs,
        runs=total_runs,
        part_hard_reservation_minutes=minutes,
        part_hard_reservation_cpu_hours=round(minutes / 60, 2),
        part_cpu_hour_ceiling=-(-minutes // 60),
        total_hard_reservation_cpu_hours=round(minutes * len(EVALUATION_PART_SEEDS) / 60, 2),
        hard_reservation_arithmetic='One array per maze and agent holds the five arms (four for plain ACS2) for the five seeds of a part, so every element is reserved at its own agent limit. Each part is a separate result root submitted when the grant can cover its whole reservation; the four parts together reserve more than the grant has left, but never at once.',
        expected_cpu_hours=round(ONLINE_GRID_CPU_HOURS * total_runs / ONLINE_GRID_RUNS, 1),
        expected_cpu_hours_note=f'information only: the grid used {ONLINE_GRID_CPU_HOURS} CPU-hours for {ONLINE_GRID_RUNS} runs, scaled to {total_runs} runs',
    )


def evaluation_protocol():
    configurations = online_configurations(online_limits(GRID_MAX_CPU_MINUTES), EVALUATION_BLOCKS, evaluation_groups())
    cost = evaluation_cost(configurations)
    online = online_protocol()
    parts = [dict(stage=ONLINE_GRID_STAGE, part=number, seeds=list(seeds), concurrency=EVALUATION_CONCURRENCY,
                  runs=cost['part_runs'], maximum_batch_runs=EVALUATION_MAXIMUM_BATCH_RUNS,
                  pilot_allocation_cpu_seconds=0, phase_cpu_hour_limit=cost['part_cpu_hour_ceiling'],
                  result_root=f'~/compaction_runs/evaluation-part-{number}')
             for number, seeds in enumerate(EVALUATION_PART_SEEDS, start=1)]
    return dict(
        schema=1,
        stage='registered_pending_approval',
        approved=False,
        approval=dict(record='evaluation-approval.json',
                      note='The user approves this file by hash in evaluation-approval.json; execution.py refuses to print or derive the evaluation manifests without a matching record. The ceiling in the record is the reservation of one part.'),
        experiment='rule-compaction',
        measurement=EVALUATION_MEASUREMENT,
        purpose='The final comparison of the registered split: the arms, trigger and specifications of the online grid, unchanged, on the untouched test block and seeds 42-61, to confirm or reject the validation readings of the grid.',
        protocol=PROTOCOL_ID,
        pair_protocol_sha256=sha256(PAIR_PROTOCOL),
        split=dict(mazes=list(EVALUATION_MAZES), claim_mazes=list(UNTOUCHED_BY_TUNING), block='test',
                   evaluated_blocks=list(EVALUATION_BLOCKS), seeds=list(EVALUATION_SEEDS),
                   note='acs2-measure evaluates every block when no restriction is given; the claims read the test block on the mazes untouched by tuning, and the other blocks are diagnostics. Evaluation is read-only, so the test block does not change learning.'),
        success_measures=SUCCESS_MEASURES,
        trigger=online['trigger'],
        arms=online['arms'],
        methods=online['methods'],
        source=dict(grid_root=ONLINE_GRID_ROOT, grid_commit=ONLINE_GRID_COMMIT, readings='RULE_COMPACTION_HANDOFF.md'),
        row_labels=online['row_labels'],
        audit_note=online['audit_note'],
        command_template='acs2-measure --task TASK --cap CAP --pool full --encoding coordinates --protocol maze-pairs-v1 --agents RUN_NAME [--vcp-temperature 24] [--compaction SPECIFICATION] --seeds SEED --targets TARGETS --out OUT',
        configurations=configurations,
        cost=cost,
        execution=dict(partition=PARTITION, cpu_model=CPU_MODEL, memory_mib=MEMORY_MIB, job_name=EVALUATION_JOB_NAME,
                       first_row_timeout_seconds=FIRST_ROW_TIMEOUT_SECONDS, batch_by='group',
                       phase_cpu_hour_limit=cost['part_cpu_hour_ceiling'], parts=parts),
        before_cluster_use=[
            'The user approves this registration (evaluation-approval.json carrying its SHA-256 and the part ceiling).',
            'Check the grant before each part: used plus queued reservations plus the part reservation must fit the grant.',
            'Submit the parts in order, each to its own result root, from this line\'s own clone.',
        ],
    )


def reliability_methods():
    return {f"{kind}_{'' if guarded else 'unguarded_'}reliability_{round(100 * threshold):03d}":
            dict(operators=[dict(kind=kind, guarded=guarded)], idle_audits=1, theta_r=threshold)
            for kind, guarded, thresholds in RELIABILITY_ARMS for threshold in thresholds}


def reliability_specifications():
    return online_specifications(reliability_methods())


def reliability_cost(configurations):
    array = online_array_limits(configurations)
    runs = online_runs_per_array(configurations, RELIABILITY_SEEDS)
    minutes = sum(runs[group] * limit for group, limit in array.items())
    return dict(
        limit_rule='the evaluation rule: the online rule applied to the ten-seed grid maximum CPU minutes per maze and plain agent',
        array_limit_minutes=array,
        runs_per_array=runs,
        runs=sum(runs.values()),
        hard_reservation_minutes=minutes,
        cpu_hour_ceiling=-(-minutes // 60),
    )


def reliability_protocol():
    methods = reliability_methods()
    configurations = online_configurations(online_limits(GRID_MAX_CPU_MINUTES), groups=evaluation_groups(),
                                           methods=methods, mazes=RELIABILITY_MAZES)
    cost = reliability_cost(configurations)
    online = online_protocol()
    return dict(
        schema=1,
        stage='registered_pending_approval',
        approved=False,
        approval=dict(record='reliability-approval.json',
                      note='execution.py refuses to print or derive the manifest without a record that carries the hash of this file and its ceiling.'),
        experiment='rule-compaction',
        measurement=RELIABILITY_MEASUREMENT,
        purpose='Measure whether the reliability of the subsuming rule is a necessary condition of mature subsumption, and whether a lower reliability threshold helps: population, cost, knowledge and held-out success under compaction thresholds below the 0.9 used by learning, with and without the condition that the subsumer carries no mark.',
        protocol=PROTOCOL_ID,
        pair_protocol_sha256=sha256(PAIR_PROTOCOL),
        split=dict(mazes=list(RELIABILITY_MAZES), block='validation', seeds=list(RELIABILITY_SEEDS),
                   note='Tuning mazes only, so Maze5-7 stay untouched by the choice of a threshold.'),
        success_measures=SUCCESS_MEASURES,
        trigger=dict(kind='periodic', every_interactions=ONLINE_INTERVAL, clock='per_head',
                     note='the trigger, value_tolerance 0 and maturity_experience 20 of the online grid; only the operator, its value guard and theta_r of the compaction differ between arms'),
        threshold_notes=dict(
            scope='theta_r of the specification reaches only compaction. Learning keeps 0.9 for its own subsumption, and the knowledge column of a row counts only rules above 0.9 in every arm.',
            audit='The audit coverage and the census reliable count use the threshold of the arm, so they are not comparable between arms; knowledge is.',
            mark='A rule is marked at its first wrong prediction, so an unmarked rule has never failed. Its quality starts at 0.5 or more and closes 5% of the gap at every success, so experience above 20 implies at least 0.82. Mature subsumption therefore behaves identically at every threshold below 0.82, and one lower arm (0.5) covers them all.',
            operator='quality_subsumption is mature subsumption without the mark condition. Only there does the threshold decide whether a rule that has failed may replace another, so these arms answer the question.',
            lowest='0.1 equals theta_i, below which learning deletes a rule, so that arm in effect drops the reliability condition; experience, action, effect and condition inclusion stay.',
            guard='A value guard with tolerance 0 also stops most unreliable subsumers, because fitness is quality times reward; the unguarded arms show the effect of the threshold alone.',
        ),
        reference=dict(root=ONLINE_GRID_ROOT, commit=ONLINE_GRID_COMMIT, arms=['none', 'mature_subsumption'],
                       note='The arms without compaction and with the guarded threshold 0.9 are not repeated; the same seeds and mazes of the online grid are the paired reference.'),
        arms=online_arms(methods),
        audit_note=online['audit_note'],
        command_template=online['command_template'],
        configurations=configurations,
        cost=cost,
        execution=dict(partition=PARTITION, cpu_model=CPU_MODEL, memory_mib=MEMORY_MIB, job_name=RELIABILITY_JOB_NAME,
                       first_row_timeout_seconds=FIRST_ROW_TIMEOUT_SECONDS, batch_by='group',
                       grid=dict(stage=ONLINE_GRID_STAGE, seeds=list(RELIABILITY_SEEDS),
                                 concurrency=RELIABILITY_CONCURRENCY, runs=cost['runs'],
                                 maximum_batch_runs=RELIABILITY_MAXIMUM_BATCH_RUNS, pilot_allocation_cpu_seconds=0,
                                 phase_cpu_hour_limit=cost['cpu_hour_ceiling'],
                                 result_root='~/compaction_runs/reliability-grid')),
    )
