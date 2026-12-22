import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from execution import (GRID_STAGE, ONLINE_REGISTRATION, approved_online_registration, authorization_manifest,
                       online_grid_manifest, printed_manifest)
from protocol import EVALUATION_MAZES, ROOT, load, sha256

sys.path.append(str(ROOT / 'experiments/grid'))

import collect
import execution
from grid_protocol import atomic_json
from submit import require_authorization, run_batches, submit

ACCOUNT = patch.dict(os.environ, {'WCSS_USER': 'tester', 'WCSS_ACCOUNT': 'tester-account',
                                  'WCSS_GRANT_CPU_HOURS': '500'})
DATA = load(ONLINE_REGISTRATION)


def setUpModule():
    ACCOUNT.start()


def tearDownModule():
    ACCOUNT.stop()


class Approved(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.approval = Path(directory.name) / 'online-approval.json'
        atomic_json(self.approval, dict(approved=True, plan_sha256=sha256(ONLINE_REGISTRATION),
                                        phase_cpu_hour_limit=DATA['execution']['grid']['phase_cpu_hour_limit']))
        patcher = patch('execution.ONLINE_APPROVAL', self.approval)
        patcher.start()
        self.addCleanup(patcher.stop)

    def registered(self):
        return approved_online_registration()


class DerivationTests(Approved):
    def test_the_grid_is_ten_seeds_on_six_mazes_in_three_cost_classes_per_maze(self):
        manifest = online_grid_manifest(*self.registered())
        self.assertEqual(manifest['stage'], GRID_STAGE)
        self.assertEqual(manifest['measurement'], 'online_compaction')
        self.assertEqual(manifest['seeds'], list(range(42, 52)))
        self.assertEqual(manifest['batch_by'], 'group')
        self.assertEqual(manifest['maximum_batch_runs'], 240)
        self.assertEqual(manifest['phase_cpu_hour_limit'], DATA['cost']['cpu_hour_ceiling'])
        self.assertEqual(manifest['pilot_allocation_cpu_seconds'], 0)
        self.assertEqual(len(manifest['agents']), 14)
        batches = run_batches(manifest)
        self.assertEqual([len(batch) for batch in batches], [50, 50, 240] * 6)
        self.assertEqual([batch[0][0]['registered_id'] for batch in batches[::3]], list(EVALUATION_MAZES))
        self.assertEqual(sum(map(len, batches)), DATA['execution']['grid']['runs'])
        self.assertEqual(sum(map(len, batches)), 2040)

    def test_every_configuration_resolves_its_pair_registration_and_its_own_agents(self):
        pairs = {entry['id']: entry for entry in load(ROOT / 'experiments/maze-baselines/pair-protocol.json')['configurations']}
        manifest = online_grid_manifest(*self.registered())
        for configuration in manifest['configurations']:
            self.assertEqual(configuration['registration'], pairs[configuration['registered_id']])
            self.assertTrue(configuration['id'].startswith(f"{configuration['registered_id']}_{configuration['row_arm']}_"))
        identifiers = [entry['id'] for entry in manifest['configurations']]
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_specification_paths_resolve_the_way_the_node_resolves_them(self):
        manifest = online_grid_manifest(*self.registered())
        for configuration in manifest['configurations']:
            for run, settings in configuration['agent_settings'].items():
                with self.subTest(configuration=configuration['id'], run=run):
                    arguments = collect.compaction_arguments(settings, ROOT)
                    if configuration['row_arm'] == 'none':
                        self.assertEqual(arguments, [])
                    else:
                        self.assertEqual(arguments, ['--compaction', str(ROOT / settings['compaction'])])
                        self.assertTrue(Path(arguments[1]).is_file())

    def test_the_pilot_is_completed_and_no_pilot_manifest_can_be_derived_or_printed(self):
        self.assertEqual(DATA['execution']['pilot']['stage'], 'completed')
        self.assertEqual(DATA['execution']['pilot']['commit'], 'd3b971f')
        with self.assertRaises(SystemExit):
            with patch('sys.argv', ['execution.py', '--print-manifest', 'online-pilot']), contextlib.redirect_stderr(io.StringIO()):
                execution.main()
        with self.assertRaises(ValueError):
            authorization_manifest(dict(stage='authorized_cost_pilot', measurement='online_compaction'))

    def test_the_shared_entry_point_derives_the_grid_and_refuses_an_altered_registration(self):
        grid = printed_manifest('online-grid', ROOT)
        self.assertEqual(grid['authorization_sha256'], sha256(ONLINE_REGISTRATION))
        self.assertEqual(authorization_manifest(dict(stage=GRID_STAGE, measurement='online_compaction'), ONLINE_REGISTRATION),
                         {key: value for key, value in grid.items() if not key.startswith('authorization_')})
        with self.assertRaises(ValueError):
            authorization_manifest(dict(stage='approved_cost_pilot', measurement='online_compaction'), ONLINE_REGISTRATION)
        with tempfile.TemporaryDirectory() as temporary:
            altered = Path(temporary) / 'online-protocol.json'
            altered.write_bytes(ONLINE_REGISTRATION.read_bytes() + b' ')
            with self.assertRaises(ValueError):
                authorization_manifest(dict(stage=GRID_STAGE, measurement='online_compaction'), altered)


class ApprovalTests(Approved):
    def test_it_is_refused_without_a_matching_approval_record(self):
        for changes in (dict(approved=False), dict(plan_sha256='0' * 64), dict(phase_cpu_hour_limit=1)):
            with self.subTest(changes=changes):
                atomic_json(self.approval, dict(load(self.approval), **changes))
                with self.assertRaises(ValueError):
                    approved_online_registration()
                with self.assertRaises(ValueError):
                    printed_manifest('online-grid', ROOT)
                atomic_json(self.approval, dict(approved=True, plan_sha256=sha256(ONLINE_REGISTRATION),
                                                phase_cpu_hour_limit=DATA['execution']['grid']['phase_cpu_hour_limit']))

    def test_a_missing_approval_record_is_refused(self):
        missing = self.approval.with_name('absent.json')
        with patch('execution.ONLINE_APPROVAL', missing), self.assertRaises(ValueError):
            printed_manifest('online-grid', ROOT)

    def test_a_changed_specification_file_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            for arm in DATA['arms']:
                if 'specification' in arm:
                    target = Path(temporary) / arm['specification']
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes((ROOT / arm['specification']).read_bytes() + b' ')
            with patch('execution.ROOT', Path(temporary)), self.assertRaises(ValueError):
                printed_manifest('online-grid', ROOT)


class SharedPathTests(Approved):
    def fixtures(self, base):
        binary = base / 'clone/target/x86_64-unknown-linux-musl/release/acs2-measure'
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b'binary')
        (base / 'clone/fixtures').mkdir()
        atomic_json(base / 'clone/fixtures/goal_measurement_regression.json',
                    dict(configurations=[dict(rows=[dict(preset={'preset': 1})])]))

    def scheduler(self, commands):
        header = 'JobID|JobIDRaw|CPUTimeRAW|TotalCPU|AllocCPUS|ElapsedRaw|MaxRSS|State|ExitCode|NodeList|Partition|Start|End\n'
        identifiers = iter(range(1000, 1100))

        def execute(command):
            commands.append(command)
            if command[0] == 'git':
                return 'a' * 40 if command[-1] == 'HEAD' else ''
            if command[0] == 'sshare':
                return '0'
            if command[0] == 'squeue':
                return ''
            if command[0] == 'sacct':
                return header
            if command[0] == 'sbatch':
                return 'accepted' if '--test-only' in command else str(next(identifiers))
            raise AssertionError(command)
        return execute

    def in_process(self, manifest, registration_path=None):
        return authorization_manifest(manifest, registration_path)

    def test_impostors_are_refused(self):
        plan = printed_manifest('online-grid', ROOT)
        with patch('grid_authorization.derive_manifest', side_effect=self.in_process), tempfile.TemporaryDirectory() as temporary:
            require_authorization(Path(temporary), plan, 'unused', self.approval)
            for field, value in (('agents', ['acs2']), ('seeds', [43]), ('phase_cpu_hour_limit', 6),
                                 ('configurations', plan['configurations'][:-1]), ('batch_by', 'configuration'),
                                 ('maximum_batch_runs', 40), ('unregistered', True)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    require_authorization(Path(temporary), dict(plan, **{field: value}), 'unused', self.approval)

    def test_the_grid_is_18_chained_arrays_inside_the_ceiling(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            self.fixtures(base)
            manifest = base / 'grid-manifest.json'
            atomic_json(manifest, printed_manifest('online-grid', ROOT))
            commands = []
            with patch('grid_authorization.derive_manifest', side_effect=self.in_process), \
                    patch('submit.execute', side_effect=self.scheduler(commands)), contextlib.redirect_stdout(io.StringIO()):
                submit(base / 'grid', manifest, base / 'clone', self.approval)
            submitted = [command for command in commands if command[0] == 'sbatch' and '--test-only' not in command]
            limits = DATA['cost']['array_limit_minutes']
            self.assertEqual([next(part for part in command if part.startswith('--time=')) for command in submitted],
                             [f'--time={limit}' for limit in limits.values()])
            self.assertEqual(len(submitted), 18)
            for command, runs in zip(submitted, DATA['cost']['runs_per_array'].values()):
                self.assertIn(f'--array=0-{runs - 1}%40', command)
                self.assertIn('--mem=1024M', command)
                self.assertIn('--job-name=rule-compaction-online', command)
            self.assertFalse(any(part.startswith('--dependency') for part in submitted[0]))
            for number in range(1, 18):
                self.assertIn(f'--dependency=afterok:{1000 + number - 1}', submitted[number])
            ledger = json.loads((base / 'grid/ledger.json').read_text())
            self.assertEqual(sum(len(entry['runs']) for entry in ledger), 2040)
            reserved = sum(len(entry['runs']) * max(run['limit_seconds'] for run in entry['runs']) for entry in ledger)
            self.assertEqual(reserved, DATA['cost']['hard_reservation_cpu_seconds'])
            self.assertLessEqual(reserved / 3600, DATA['cost']['cpu_hour_ceiling'])
            runs = [(run['configuration_id'], run['agent'], run['seed']) for run in ledger[0]['runs']]
            self.assertEqual(runs[0], ('maze4_c5_pairs_none_acs2vcp_k4', 'acs2vcp_k4', 42))
            self.assertEqual(runs[-1], ('maze4_c5_pairs_mature_subsumption_idle_acs2vcp_k4',
                                        'acs2vcp_k4_compacting', 51))


EVALUATION = load(execution.EVALUATION_REGISTRATION)


class EvaluationTests(Approved):
    def setUp(self):
        super().setUp()
        self.approval = self.approval.with_name('evaluation-approval.json')
        atomic_json(self.approval, dict(approved=True, plan_sha256=sha256(execution.EVALUATION_REGISTRATION),
                                        phase_cpu_hour_limit=EVALUATION['execution']['phase_cpu_hour_limit']))
        patcher = patch('execution.EVALUATION_APPROVAL', self.approval)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_evaluation_is_four_parts_of_five_seeds_on_every_block(self):
        seeds = []
        for number in range(1, 5):
            manifest = printed_manifest(f'evaluation-part-{number}', ROOT)
            seeds.extend(manifest['seeds'])
            self.assertEqual(manifest['measurement'], 'online_compaction_evaluation')
            self.assertEqual(manifest['approval_record'], 'evaluation-approval.json')
            self.assertTrue(all(entry['evaluation_blocks'] == ['training', 'validation', 'test']
                                for entry in manifest['configurations']))
            batches = run_batches(manifest)
            self.assertEqual(len(batches), 42)
            self.assertEqual(sorted({len(batch) for batch in batches}), [20, 25])
            self.assertEqual(sum(map(len, batches)), 1020)
            request = dict(stage=GRID_STAGE, measurement='online_compaction_evaluation', seeds=manifest['seeds'])
            self.assertEqual(authorization_manifest(request, execution.EVALUATION_REGISTRATION),
                             {key: value for key, value in manifest.items() if not key.startswith('authorization_')})
        self.assertEqual(seeds, list(range(42, 62)))
        with self.assertRaises(ValueError):
            authorization_manifest(dict(stage=GRID_STAGE, measurement='online_compaction_evaluation', seeds=[42]),
                                   execution.EVALUATION_REGISTRATION)

    def test_a_part_is_42_chained_arrays_inside_its_ceiling(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            SharedPathTests.fixtures(self, base)
            manifest = base / 'part-manifest.json'
            atomic_json(manifest, printed_manifest('evaluation-part-1', ROOT))
            commands = []
            with patch('grid_authorization.derive_manifest', side_effect=lambda plan, path=None: authorization_manifest(plan, path)), \
                    patch('submit.execute', side_effect=SharedPathTests.scheduler(self, commands)), contextlib.redirect_stdout(io.StringIO()):
                submit(base / 'part', manifest, base / 'clone', self.approval)
            submitted = [command for command in commands if command[0] == 'sbatch' and '--test-only' not in command]
            self.assertEqual(len(submitted), 42)
            self.assertIn('--job-name=rule-compaction-evaluation', submitted[0])
            ledger = json.loads((base / 'part/ledger.json').read_text())
            reserved = sum(len(entry['runs']) * max(run['limit_seconds'] for run in entry['runs']) for entry in ledger)
            self.assertEqual(reserved, EVALUATION['cost']['part_hard_reservation_minutes'] * 60)
            self.assertLessEqual(reserved / 3600, EVALUATION['execution']['phase_cpu_hour_limit'])



class ReliabilityTests(unittest.TestCase):
    def test_the_grid_changes_only_the_operator_guard_and_threshold_of_the_online_specification(self):
        data = load(execution.RELIABILITY_REGISTRATION)
        with tempfile.TemporaryDirectory() as temporary:
            approval = Path(temporary) / 'reliability-approval.json'
            atomic_json(approval, dict(approved=True, plan_sha256=sha256(execution.RELIABILITY_REGISTRATION),
                                       phase_cpu_hour_limit=data['cost']['cpu_hour_ceiling']))
            with patch('execution.RELIABILITY_APPROVAL', approval):
                manifest = printed_manifest('reliability-grid', ROOT)
                derived = authorization_manifest(dict(stage=GRID_STAGE, measurement='reliability_threshold'),
                                                 execution.RELIABILITY_REGISTRATION)
            with patch('execution.RELIABILITY_APPROVAL', approval.with_name('absent.json')), self.assertRaises(ValueError):
                printed_manifest('reliability-grid', ROOT)
        self.assertEqual(derived, {key: value for key, value in manifest.items() if not key.startswith('authorization_')})
        self.assertEqual([len(batch) for batch in run_batches(manifest)], [90] * 14)
        seen = set()
        for configuration in manifest['configurations']:
            for run, settings in configuration['agent_settings'].items():
                suffix = '_without_evidence' if run == 'acs2_compacting' else ''
                base = load(ROOT / f'experiments/rule-compaction/specifications/online_mature_subsumption_periodic{suffix}.json')
                specification = load(ROOT / settings['compaction'])
                operator = specification['operators'][0]
                seen.add((operator['kind'], operator['guarded'], specification['theta_r']))
                self.assertEqual(dict(specification, theta_r=0.9, operators=base['operators']), base)
        self.assertEqual(seen, {('mature_subsumption', True, 0.5), ('mature_subsumption', False, 0.9),
                                ('mature_subsumption', False, 0.5), ('quality_subsumption', True, 0.5),
                                ('quality_subsumption', True, 0.1), ('quality_subsumption', False, 0.9),
                                ('quality_subsumption', False, 0.7), ('quality_subsumption', False, 0.5),
                                ('quality_subsumption', False, 0.1)})


if __name__ == '__main__':
    unittest.main()
