import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / 'grid'))
from agent_names import plain_family

HELPS = json.loads(Path(__file__).with_name('evaluation-protocol.json').read_text())['success_measures']['helps']
T_CRITICAL = (12.706205, 4.302653, 3.182446, 2.776445, 2.570582, 2.446912, 2.364624, 2.306004, 2.262157, 2.228139,
              2.200985, 2.178813, 2.160369, 2.144787, 2.131450, 2.119905, 2.109816, 2.100922, 2.093024)
QUALITY = ('success_final', 'success_mean', 'knowledge_final', 'knowledge_mean')
RATIOS = ('population', 'cost')
COUNTS = ('removed', 'reductions', 'applied', 'restored_share', 'audits', 'audits_violated', 'max_coverage_loss',
          'max_value_change', 'max_greedy_change')


def summarize_run(rows, block):
    last = rows[-1]
    success = [row['evaluation_blocks'][block]['success'] for row in rows]
    knowledge = [row['knowledge'] for row in rows]
    compaction = [row['compaction'] for row in rows if 'compaction' in row]
    if any(report['records_omitted'] for report in compaction):
        raise ValueError('reduction records were omitted from a row')
    records = [record for report in compaction for record in report['records']]
    audits = [record['audit'] for record in records if record['audit']]
    restorations = [record['restoration'] for record in records if record['restoration']]
    restorable = sum(entry['removed'] for entry in restorations)
    final = last.get('compaction')
    return dict(
        maze=last['task'], agent=plain_family(last['agent']), arm=last['arm'], seed=last['seed'],
        checkpoints=len(rows), steps=last['nominal_step'],
        success_final=success[-1], success_mean=statistics.fmean(success),
        knowledge_final=knowledge[-1], knowledge_mean=statistics.fmean(knowledge),
        population=last['population_classifiers'],
        cost=last['classifier_perception_tests_train'] + (final['work']['charged'] if final else 0),
        removed=final['removed_applied'] if final else 0,
        reductions=final['reductions'] if final else 0,
        applied=final['applied'] if final else 0,
        restored_share=sum(entry['restored'] for entry in restorations) / restorable if restorable else 0.0,
        audits=len(audits), audits_violated=sum(not audit['verdict']['accepted'] for audit in audits),
        max_coverage_loss=max((audit['coverage_loss'] for audit in audits), default=0.0),
        max_value_change=max((audit['max_value_change'] for audit in audits), default=0.0),
        max_greedy_change=max((audit['greedy_change_fraction'] for audit in audits), default=0.0))


def load_runs(roots, block, mazes=None, seeds=None):
    runs = {}
    for root in roots:
        paths = sorted(Path(root).rglob('rows.jsonl'))
        if not paths:
            raise ValueError(f'{root}: no rows.jsonl')
        for path in paths:
            completion = json.loads(path.with_name('completion.json').read_text())
            if completion['exit_code'] != 0 or completion['rows_seen'] != completion['rows_expected']:
                raise ValueError(f'{path}: incomplete run')
            lines = path.read_text().splitlines()
            head = json.loads(lines[0])
            if (mazes and head['task'] not in mazes) or (seeds and head['seed'] not in seeds):
                continue
            run = summarize_run([json.loads(line) for line in lines], block)
            key = (run['maze'], run['agent'], run['arm'], run['seed'])
            if runs.setdefault(key, run) != run:
                raise ValueError(f'{path}: differs from another run of the same maze, agent, arm and seed')
    return [runs[key] for key in sorted(runs)]


def interval(values):
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, math.nan, math.nan
    half = T_CRITICAL[len(values) - 2] * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - half, mean + half


def helps(cell):
    return (cell['cost_ratio'] <= 1 - HELPS['minimum_matching_test_reduction']
            and all(cell[f'd_{name}'] >= -HELPS['maximum_held_out_success_loss' if name.startswith('success')
                                               else 'maximum_knowledge_loss'] for name in QUALITY))


def summarize(runs):
    cells = {}
    for run in runs:
        cells.setdefault((run['maze'], run['agent'], run['arm']), {})[run['seed']] = run
    result = []
    for (maze, agent, arm), mine in sorted(cells.items()):
        cell = dict(maze=maze, agent=agent, arm=arm, seeds=len(mine))
        cell.update({name: statistics.fmean(run[name] for run in mine.values()) for name in QUALITY + RATIOS + COUNTS})
        if arm != 'none':
            reference = cells.get((maze, agent, 'none'), {})
            if missing := sorted(set(mine) - set(reference)):
                raise ValueError(f'{maze} {agent} {arm}: no reference run for seeds {missing}')
            compared = [(f'd_{name}', [run[name] - reference[seed][name] for seed, run in mine.items()])
                        for name in QUALITY]
            compared += [(f'{name}_ratio', [run[name] / reference[seed][name] for seed, run in mine.items()])
                         for name in RATIOS]
            for name, values in compared:
                cell[name], cell[name + '_low'], cell[name + '_high'] = interval(values)
            cell['helps'] = helps(cell)
        result.append(cell)
    return result


def across_mazes(cells):
    groups = {}
    for cell in cells:
        if cell['arm'] != 'none':
            groups.setdefault((cell['agent'], cell['arm']), []).append(cell)
    names = [f'd_{name}' for name in QUALITY] + [f'{name}_ratio' for name in RATIOS]
    return [dict(agent=agent, arm=arm, mazes=len(group), helps=sum(cell['helps'] for cell in group),
                 success_final_significant_drops=sum(cell['d_success_final_high'] < 0 for cell in group),
                 **{f'median_{name}': statistics.median(cell[name] for cell in group) for name in names},
                 **{f'worst_{name}': min(cell[name] for cell in group) for name in names if name.startswith('d_')})
            for (agent, arm), group in sorted(groups.items())]


def write(path, rows):
    fields = list(dict.fromkeys(name for row in rows for name in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('roots', nargs='+')
    parser.add_argument('--block', required=True, choices=('training', 'validation', 'test'))
    parser.add_argument('--mazes', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--out', required=True, type=Path)
    arguments = parser.parse_args()
    runs = load_runs(arguments.roots, arguments.block, arguments.mazes, arguments.seeds)
    cells = summarize(runs)
    arguments.out.mkdir(parents=True, exist_ok=True)
    write(arguments.out / f'runs_{arguments.block}.csv', runs)
    write(arguments.out / f'cells_{arguments.block}.csv', cells)
    write(arguments.out / f'agents_{arguments.block}.csv', across_mazes(cells))


if __name__ == '__main__':
    main()
