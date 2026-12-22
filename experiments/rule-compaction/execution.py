import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REGISTRATION = HERE / 'shadow-protocol.json'
APPROVAL = HERE / 'approval.json'
ONLINE_REGISTRATION = HERE / 'online-protocol.json'
ONLINE_APPROVAL = HERE / 'online-approval.json'
ONLINE_MEASUREMENT = 'online_compaction'
EVALUATION_REGISTRATION = HERE / 'evaluation-protocol.json'
EVALUATION_APPROVAL = HERE / 'evaluation-approval.json'
EVALUATION_MEASUREMENT = 'online_compaction_evaluation'
RELIABILITY_REGISTRATION = HERE / 'reliability-protocol.json'
RELIABILITY_APPROVAL = HERE / 'reliability-approval.json'
RELIABILITY_MEASUREMENT = 'reliability_threshold'
PAIR_PROTOCOL = ROOT / 'experiments/maze-baselines/pair-protocol.json'
EXPERIMENT = 'rule-compaction'
PILOT_STAGE = 'authorized_cost_pilot'
GRID_STAGE = 'approved_grid'
ONLINE_GRID_STAGE = 'registered_pending_approval'


def digest_of(content):
    return hashlib.sha256(content).hexdigest()


def approved_registration(registration_path=None):
    content = REGISTRATION.read_bytes()
    if registration_path is not None and Path(registration_path).read_bytes() != content:
        raise ValueError('registration differs from the committed shadow protocol')
    digest = digest_of(content)
    registration = json.loads(content)
    approval = json.loads(APPROVAL.read_text())
    if registration.get('approved') is not True or registration['experiment'] != EXPERIMENT:
        raise ValueError('the shadow protocol is not approved')
    if approval.get('approved') is not True or approval.get('plan_sha256') != digest:
        raise ValueError('the approval record does not carry the hash of the shadow protocol')
    if approval.get('phase_cpu_hour_limit') != registration['cost']['cpu_hour_ceiling']:
        raise ValueError('the approval record differs from the registered CPU-hour ceiling')
    return registration, digest


def approved_record(registration_file, approval_file, measurement, name, ceiling, registration_path):
    if not approval_file.exists():
        raise ValueError(approval_file.name + ' is missing')
    content = registration_file.read_bytes()
    if registration_path is not None and Path(registration_path).read_bytes() != content:
        raise ValueError('registration differs from the committed ' + name)
    digest = digest_of(content)
    registration = json.loads(content)
    approval = json.loads(approval_file.read_text())
    if registration['experiment'] != EXPERIMENT or registration['measurement'] != measurement:
        raise ValueError('this is not the ' + name)
    if approval.get('approved') is not True or approval.get('plan_sha256') != digest:
        raise ValueError('the approval record does not carry the hash of the ' + name)
    if approval.get('phase_cpu_hour_limit') != ceiling(registration):
        raise ValueError('the approval record differs from the registered CPU-hour ceiling')
    return registration, digest


def approved_online_registration(registration_path=None):
    return approved_record(ONLINE_REGISTRATION, ONLINE_APPROVAL, ONLINE_MEASUREMENT, 'online protocol',
                           lambda registration: registration['execution']['grid']['phase_cpu_hour_limit'],
                           registration_path)


def approved_evaluation_registration(registration_path=None):
    return approved_record(EVALUATION_REGISTRATION, EVALUATION_APPROVAL, EVALUATION_MEASUREMENT, 'evaluation protocol',
                           lambda registration: registration['execution']['phase_cpu_hour_limit'], registration_path)


def approved_reliability_registration(registration_path=None):
    return approved_record(RELIABILITY_REGISTRATION, RELIABILITY_APPROVAL, RELIABILITY_MEASUREMENT, 'reliability protocol',
                           lambda registration: registration['execution']['grid']['phase_cpu_hour_limit'],
                           registration_path)


def verify_inputs(registration):
    if digest_of(PAIR_PROTOCOL.read_bytes()) != registration['pair_protocol_sha256']:
        raise ValueError('the pair protocol differs from the registered one')
    for arm in registration['arms']:
        for key in ('shadow_specification', 'specification'):
            if key in arm and digest_of((ROOT / arm[key]).read_bytes()) != arm[key + '_sha256']:
                raise ValueError('a specification differs from its registered hash: ' + arm['run_name'])


def configurations(registration):
    pairs = {entry['id']: entry for entry in json.loads(PAIR_PROTOCOL.read_text())['configurations']}
    result = []
    for entry in registration['configurations']:
        configuration = copy.deepcopy(entry)
        configuration['registration'] = pairs[entry.get('registered_id', entry['id'])]
        result.append(configuration)
    return result


def manifest(registration, digest, stage, seeds, concurrency, pilot_allocation_cpu_seconds, limit=None):
    execution = registration['execution']
    return dict(stage=stage, experiment=EXPERIMENT, seeds=list(seeds),
                agents=list(dict.fromkeys(arm['run_name'] for arm in registration['arms'])),
                partition=execution['partition'], cpu_model=execution['cpu_model'],
                memory_mib=execution['memory_mib'], concurrency=concurrency,
                phase_cpu_hour_limit=execution['phase_cpu_hour_limit'] if limit is None else limit,
                first_row_timeout_seconds=execution['first_row_timeout_seconds'],
                pilot_allocation_cpu_seconds=pilot_allocation_cpu_seconds,
                job_name=execution['job_name'], registration_sha256=digest,
                configurations=configurations(registration))


def pilot_manifest(registration, digest):
    pilot = registration['execution']['pilot']
    return manifest(registration, digest, PILOT_STAGE, pilot['seeds'], pilot['concurrency'],
                    pilot['pilot_allocation_cpu_seconds'])


def grid_manifest(registration, digest):
    grid = registration['execution']['grid']
    return manifest(registration, digest, GRID_STAGE, grid['seeds'], grid['concurrency'],
                    grid['pilot_allocation_cpu_seconds'])


def online_manifest(registration, digest, section):
    if section['stage'] != ONLINE_GRID_STAGE:
        raise ValueError('the online grid is not registered for approval')
    return dict(manifest(registration, digest, GRID_STAGE, section['seeds'], section['concurrency'],
                         section['pilot_allocation_cpu_seconds'], section['phase_cpu_hour_limit']),
                measurement=registration['measurement'], batch_by=registration['execution']['batch_by'],
                maximum_batch_runs=section['maximum_batch_runs'], approval_record=registration['approval']['record'])


def online_grid_manifest(registration, digest):
    return online_manifest(registration, digest, registration['execution']['grid'])


def evaluation_part_manifest(registration, digest, seeds):
    parts = [part for part in registration['execution']['parts'] if part['seeds'] == list(seeds)]
    if len(parts) != 1:
        raise ValueError('the seeds are not a registered part of the evaluation')
    return online_manifest(registration, digest, parts[0])


def authorization_manifest(manifest, registration_path=None):
    stage = manifest.get('stage')
    if manifest.get('measurement') == EVALUATION_MEASUREMENT:
        if stage != GRID_STAGE or registration_path is None:
            raise ValueError('the evaluation requires its approved registration')
        registration, digest = approved_evaluation_registration(registration_path)
        verify_inputs(registration)
        return evaluation_part_manifest(registration, digest, manifest.get('seeds', []))
    grids = {ONLINE_MEASUREMENT: approved_online_registration, RELIABILITY_MEASUREMENT: approved_reliability_registration}
    if manifest.get('measurement') in grids:
        if stage != GRID_STAGE or registration_path is None:
            raise ValueError('the measurement grid requires its approved registration')
        registration, digest = grids[manifest['measurement']](registration_path)
        verify_inputs(registration)
        return online_grid_manifest(registration, digest)
    if stage == PILOT_STAGE:
        registration, digest = approved_registration()
        verify_inputs(registration)
        return pilot_manifest(registration, digest)
    if stage != GRID_STAGE or registration_path is None:
        raise ValueError('the shadow measurement grid requires its approved registration')
    registration, digest = approved_registration(registration_path)
    verify_inputs(registration)
    return grid_manifest(registration, digest)


def printed_manifest(stage, repository):
    if stage.startswith('evaluation-part-'):
        registration, digest = approved_evaluation_registration()
        verify_inputs(registration)
        part = registration['execution']['parts'][int(stage.rsplit('-', 1)[1]) - 1]
        path = Path(repository).resolve() / 'experiments' / EXPERIMENT / EVALUATION_REGISTRATION.name
        return dict(evaluation_part_manifest(registration, digest, part['seeds']), authorization_plan=str(path),
                    authorization_sha256=digest)
    grids = {'online-grid': (approved_online_registration, ONLINE_REGISTRATION),
             'reliability-grid': (approved_reliability_registration, RELIABILITY_REGISTRATION)}
    if stage in grids:
        approved, registration_file = grids[stage]
        registration, digest = approved()
        verify_inputs(registration)
        path = Path(repository).resolve() / 'experiments' / EXPERIMENT / registration_file.name
        return dict(online_grid_manifest(registration, digest), authorization_plan=str(path),
                    authorization_sha256=digest)
    registration, digest = approved_registration()
    verify_inputs(registration)
    if stage == 'pilot':
        return pilot_manifest(registration, digest)
    path = Path(repository).resolve() / 'experiments' / EXPERIMENT / REGISTRATION.name
    return dict(grid_manifest(registration, digest), authorization_plan=str(path), authorization_sha256=digest)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--derive-manifest', action='store_true')
    group.add_argument('--print-manifest', choices=('pilot', 'grid', 'online-grid', 'reliability-grid') + tuple(f'evaluation-part-{number}' for number in range(1, 5)))
    parser.add_argument('--repo', default=str(ROOT))
    arguments = parser.parse_args()
    if arguments.derive_manifest:
        print(json.dumps(authorization_manifest(**json.load(sys.stdin))))
    else:
        print(json.dumps(printed_manifest(arguments.print_manifest, arguments.repo), indent=2))


if __name__ == '__main__':
    main()
