import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from execution import (GRID_STAGE, ONLINE_REGISTRATION, PILOT_STAGE, approved_online_registration, authorization_manifest,
                       online_grid_manifest, online_pilot_manifest, printed_manifest)
from protocol import EVALUATION_MAZES, ROOT, load, sha256

sys.path.append(str(ROOT / 'experiments/grid'))

import collect
from agent_names import plain_family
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
                                        phase_cpu_hour_limit=DATA['execution']['pilot']['phase_cpu_hour_limit']))
        patcher = patch('execution.ONLINE_APPROVAL', self.approval)
        patcher.start()
        self.addCleanup(patcher.stop)

    def registered(self):
        return approved_online_registration()


class DerivationTests(Approved):
    def test_the_pilot_is_seed_42_on_six_mazes_one_array_per_maze(self):
        manifest = online_pilot_manifest(*self.registered())
        self.assertEqual(manifest['stage'], PILOT_STAGE)
        self.assertEqual(manifest['measurement'], 'online_compaction')
        self.assertEqual(manifest['seeds'], [42])
        self.assertEqual(manifest['batch_by'], 'group')
        self.assertEqual(manifest['phase_cpu_hour_limit'], DATA['cost']['pilot_cpu_hour_ceiling'])
        self.assertEqual(manifest['pilot_allocation_cpu_seconds'], 0)
        self.assertEqual(len(manifest['agents']), 14)
        batches = run_batches(manifest)
        self.assertEqual(len(batches), 6)
        self.assertEqual([len(batch) for batch in batches], [27] * 6)
        self.assertEqual([batch[0][0]['registered_id'] for batch in batches], list(EVALUATION_MAZES))
        self.assertEqual(sum(map(len, batches)), DATA['execution']['pilot']['runs'])

    def test_every_configuration_resolves_its_pair_registration_and_its_own_agents(self):
        pairs = {entry['id']: entry for entry in load(ROOT / 'experiments/maze-baselines/pair-protocol.json')['configurations']}
        manifest = online_pilot_manifest(*self.registered())
        for configuration in manifest['configurations']:
            self.assertEqual(configuration['registration'], pairs[configuration['registered_id']])
            self.assertEqual(configuration['id'], f"{configuration['registered_id']}_{configuration['row_arm']}")
        identifiers = [entry['id'] for entry in manifest['configurations']]
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_specification_paths_resolve_the_way_the_node_resolves_them(self):
        manifest = online_pilot_manifest(*self.registered())
        for configuration in manifest['configurations']:
            for run, settings in configuration['agent_settings'].items():
                with self.subTest(configuration=configuration['id'], run=run):
                    arguments = collect.compaction_arguments(settings, ROOT)
                    if configuration['row_arm'] == 'none':
                        self.assertEqual(arguments, [])
                    else:
                        self.assertEqual(arguments, ['--compaction', str(ROOT / settings['compaction'])])
                        self.assertTrue(Path(arguments[1]).is_file())

    def test_the_grid_is_refused_while_its_limits_are_a_draft(self):
        registration, digest = self.registered()
        with self.assertRaises(ValueError):
            online_grid_manifest(registration, digest)
        with self.assertRaises(ValueError):
            printed_manifest('online-grid', ROOT)
        with self.assertRaises(ValueError):
            authorization_manifest(dict(stage=GRID_STAGE, measurement='online_compaction'), ONLINE_REGISTRATION)
        self.assertEqual(registration['execution']['grid']['stage'], 'draft_limits_after_pilot')

    def test_a_re_registered_grid_would_derive_ten_seeds_and_the_pilot_allocation(self):
        registration, digest = self.registered()
        registration = copy.deepcopy(registration)
        registration['execution']['grid'].update(stage=GRID_STAGE, phase_cpu_hour_limit=2000)
        manifest = online_grid_manifest(registration, digest)
        self.assertEqual(manifest['seeds'], list(range(42, 52)))
        self.assertEqual(manifest['pilot_allocation_cpu_seconds'], DATA['cost']['pilot_hard_reservation_minutes'] * 60)
        self.assertEqual([len(batch) for batch in run_batches(manifest)], [270] * 6)

    def test_the_shared_entry_point_derives_the_pilot_and_refuses_what_is_not_the_online_stage(self):
        pilot = online_pilot_manifest(*self.registered())
        with patch('execution.ONLINE_APPROVAL', self.approval):
            self.assertEqual(authorization_manifest(dict(stage=PILOT_STAGE, measurement='online_compaction')), pilot)
            self.assertEqual(printed_manifest('online-pilot', '/clone'), pilot)
            with self.assertRaises(ValueError):
                authorization_manifest(dict(stage='approved_cost_pilot', measurement='online_compaction'))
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
                    printed_manifest('online-pilot', ROOT)
                atomic_json(self.approval, dict(approved=True, plan_sha256=sha256(ONLINE_REGISTRATION),
                                                phase_cpu_hour_limit=DATA['execution']['pilot']['phase_cpu_hour_limit']))

    def test_a_missing_approval_record_is_refused(self):
        missing = self.approval.with_name('absent.json')
        with patch('execution.ONLINE_APPROVAL', missing), self.assertRaises(ValueError):
            authorization_manifest(dict(stage=PILOT_STAGE, measurement='online_compaction'))

    def test_a_changed_specification_file_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            for arm in DATA['arms']:
                if 'specification' in arm:
                    target = Path(temporary) / arm['specification']
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes((ROOT / arm['specification']).read_bytes() + b' ')
            with patch('execution.ROOT', Path(temporary)), self.assertRaises(ValueError):
                authorization_manifest(dict(stage=PILOT_STAGE, measurement='online_compaction'))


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
        identifiers = iter(range(1000, 1010))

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
        plan = online_pilot_manifest(*self.registered())
        with patch('grid_authorization.derive_manifest', side_effect=self.in_process), tempfile.TemporaryDirectory() as temporary:
            require_authorization(Path(temporary), plan, 'resolved-pilot')
            for field, value in (('agents', ['acs2']), ('seeds', [43]), ('phase_cpu_hour_limit', 6),
                                 ('configurations', plan['configurations'][:-1]), ('batch_by', 'configuration'),
                                 ('unregistered', True)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    require_authorization(Path(temporary), dict(plan, **{field: value}), 'resolved-pilot')
            changed = copy.deepcopy(plan)
            changed['configurations'][1]['agent_settings']['acs2_compacting']['compaction_sha256'] = '0' * 64
            with self.assertRaises(ValueError):
                require_authorization(Path(temporary), changed, 'resolved-pilot')

    def test_the_pilot_is_six_chained_arrays_of_27_runs_at_the_array_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            self.fixtures(base)
            manifest = base / 'pilot-manifest.json'
            atomic_json(manifest, printed_manifest('online-pilot', base / 'clone'))
            commands = []
            with patch('grid_authorization.derive_manifest', side_effect=self.in_process), \
                    patch('submit.execute', side_effect=self.scheduler(commands)), contextlib.redirect_stdout(io.StringIO()):
                submit(base / 'pilot', manifest, base / 'clone')
            submitted = [command for command in commands if command[0] == 'sbatch' and '--test-only' not in command]
            limits = DATA['cost']['array_limit_minutes']
            self.assertEqual([next(part for part in command if part.startswith('--time=')) for command in submitted],
                             [f'--time={limits[maze]}' for maze in EVALUATION_MAZES])
            for command in submitted:
                self.assertIn('--array=0-26%27', command)
                self.assertIn('--mem=1024M', command)
                self.assertIn('--job-name=rule-compaction-online', command)
            self.assertFalse(any(part.startswith('--dependency') for part in submitted[0]))
            for number in range(1, 6):
                self.assertIn(f'--dependency=afterok:{1000 + number - 1}', submitted[number])
            ledger = json.loads((base / 'pilot/ledger.json').read_text())
            self.assertEqual(sum(len(entry['runs']) for entry in ledger), 162)
            reserved = sum(len(entry['runs']) * max(run['limit_seconds'] for run in entry['runs']) for entry in ledger)
            self.assertEqual(reserved, DATA['cost']['pilot_hard_reservation_cpu_seconds'])
            runs = [(run['configuration_id'], run['agent'], run['seed']) for run in ledger[0]['runs']]
            self.assertEqual(runs[0], ('maze4_c5_pairs_none', 'acs2', 42))
            self.assertEqual(runs[-1], ('maze4_c5_pairs_mature_subsumption_idle', 'acs2vcp_k4_uniform_compacting', 42))
            self.assertEqual({plain_family(agent) for _, agent, _ in runs} - {'acs2'}, {
                'acs2er', 'acs2her', 'acs2vcp_k2', 'acs2vcp_k4', 'acs2vcp_k2_uniform', 'acs2vcp_k4_uniform'})


if __name__ == '__main__':
    unittest.main()
