import json
import os
from pathlib import Path
import subprocess
import sys
import time

from grid_protocol import atomic_json, load_plan, seconds, stop_phase
from grid_attempts import select_attempts
from grid_scope import stop_path, verify_operations
from grid_identity import verify_references


def allocation_fields(details, job_id, array_id, task_id):
    records = [line for line in details.splitlines() if line.strip()]
    if len(records) != 1:
        raise ValueError('expected exactly one allocation record')
    fields = dict(field.split('=', 1) for field in records[0].split() if '=' in field)
    expected = {'JobId': job_id, 'ArrayJobId': array_id, 'ArrayTaskId': task_id}
    if any(fields.get(key) != value for key, value in expected.items()):
        raise ValueError('allocation record does not match this array element')
    return fields


def allocation_details(selector, attempts=6, pause=20, execute=subprocess.check_output, sleep=time.sleep):
    for attempt in range(attempts):
        try:
            return execute(['scontrol', 'show', 'job', '-o', selector], text=True)
        except subprocess.CalledProcessError:
            if attempt == attempts - 1:
                raise
            sleep(pause)


def main():
    marker = os.environ.get('GRID_LAUNCH_MARKER')
    if marker:
        Path(marker).touch()
    root, assignment, index = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    active_stop = root / 'STOP.json'
    if active_stop.exists():
        raise SystemExit('phase stopped; no measurement started')
    try:
        assignments = json.loads(assignment.read_text())
        plan = load_plan(root / 'plan.json', assignments['plan_sha256'])
        active_stop = stop_path(root, plan)
        if active_stop.exists():
            raise SystemExit('study stopped; no measurement started')
        verify_operations(plan)
        entry = assignments['runs'][index]
        repo = Path(assignments['measurement_repository'])
        commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip()
        if commit != plan['measurement_commit'] or dirty:
            raise ValueError('measurement source identity differs')
        job_id = os.environ['SLURM_JOB_ID']
        array_id = os.environ['SLURM_ARRAY_JOB_ID']
        task_id = os.environ['SLURM_ARRAY_TASK_ID']
        if int(task_id) != index:
            raise ValueError('array task differs from assignment index')
        selector = f'{array_id}_{task_id}'
        details = allocation_details(selector)
        fields = allocation_fields(details, job_id, array_id, task_id)
        output = (root / entry['relative_directory']).parent
        atomic_json(output.parent / 'allocation-start.json', dict(selector=selector, response=details, fields=fields))
        limit = seconds(fields['TimeLimit'])
        runtime = seconds(fields['RunTime'])
        timeout = limit - runtime - 30
        if timeout < 60:
            raise ValueError('insufficient allocation remaining for the process watchdog')
        config = next(item for item in plan['configurations'] if item['id'] == entry['configuration_id'])
        manifest = dict(configuration=config, agent=entry['agent'], seed=entry['seed'],
                        expected_host=entry.get('host'), attempt_id=entry['attempt_id'], expected_cpu_model=plan['cpu_model'],
                        expected_binary_sha256=plan['binary_sha256'], expected_preset=plan['preset'],
                        measurement_commit=commit, operations_commit=assignments['operations_commit'],
                        plan_sha256=assignments['plan_sha256'], first_row_timeout_seconds=60,
                        process_timeout_seconds=timeout, allocation_limit_seconds=limit,
                        stop_path=str(active_stop))
        manifests = output.parent / 'resolved-manifests'
        manifests.mkdir(exist_ok=True)
        path = manifests / f"{config['id']}_{entry['agent']}_s{entry['seed']}.json"
        atomic_json(path, manifest)
        command = [sys.executable, '-B', str(Path(__file__).with_name('collect.py')),
                   '--manifest', str(path), '--binary', assignments['binary'], '--commit', commit,
                   '--output', str(output), '--index', '0', '--repository', str(repo)]
        result = subprocess.run(command)
        if result.returncode:
            raise ValueError(f'collector exited {result.returncode}')
        rows = [json.loads(line) for line in (root / entry['relative_directory'] / 'rows.jsonl').read_text().splitlines()]
        identities = verify_references(plan, entry, rows)
        atomic_json(root / entry['relative_directory'] / 'identity-checks.json', identities)
        ledger = json.loads((root / 'ledger.json').read_text())
        select_attempts(root, ledger, config)
    except BaseException as error:
        if not active_stop.exists():
            stop_phase(active_stop, {'error': str(error), 'job': os.environ.get('SLURM_JOB_ID'), 'assignment': str(assignment), 'index': index})
        raise


if __name__ == '__main__':
    main()
