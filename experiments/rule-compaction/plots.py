import argparse
import json
import math
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / 'grid'))
from agent_names import canonical_run_name, plain_family

TITLES = {'acs2': 'ACS2', 'acs2er': 'ACS2ER', 'acs2her': 'ACS2HER', 'acs2vcp_k2': 'ACS2VCP k=2',
          'acs2vcp_k4': 'ACS2VCP k=4', 'acs2vcp_k2_uniform': 'ACS2VCP k=2 uniform',
          'acs2vcp_k4_uniform': 'ACS2VCP k=4 uniform'}
ARMS = {'none': ('no compaction', '#222222'),
        'cracs_blind': ('CRACS (blind)', '#d55e00'),
        'cracs_guarded': ('A1 CRACS with value guard', '#cc79a7'),
        'mature_subsumption': ('A2 mature subsumption', '#0072b2'),
        'mature_then_idle': ('A2 + A4 idle pruning', '#009e73')}
SHADOW_ENTRIES = ['mature_subsumption_exact', 'cracs_subsumption_blind', 'cracs_subsumption_guarded',
                  'mature_subsumption_then_idle_pruning']
SHADOW_COLORS = ['#0072b2', '#d55e00', '#cc79a7', '#009e73', '#e69f00', '#56b4e9', '#999999']
SHADOW_LABELS = {'mature_subsumption_exact': 'would leave: A2 mature subsumption',
                 'cracs_subsumption_blind': 'would leave: CRACS (blind)',
                 'cracs_subsumption_guarded': 'would leave: A1 CRACS with value guard',
                 'mature_subsumption_then_idle_pruning': 'would leave: A2 + A4 idle pruning'}
BAND = 'mean ± SE over seeds'


def arm_of(row):
    parameters = row.get('compaction_arm') or row.get('agent_parameters', {}).get('compaction')
    if not isinstance(parameters, dict):
        return 'none'
    operators = [(op['kind'], op.get('guarded')) for op in parameters.get('operators', [])]
    kinds = [kind for kind, _ in operators]
    if kinds == ['cracs_subsumption']:
        return 'cracs_blind' if operators[0][1] is False else 'cracs_guarded'
    if kinds == ['mature_subsumption']:
        return 'mature_subsumption'
    if kinds == ['mature_subsumption', 'idle_pruning']:
        return 'mature_then_idle'
    return '+'.join(kinds)


def load_rows(roots):
    found = {}
    for root in roots:
        for path in sorted(Path(root).rglob('rows.jsonl')):
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if 'actual_steps' not in row and 'row' in row:
                    row = row['row']
                agent = canonical_run_name(row['agent'])
                key = (row['task'], plain_family(agent), arm_of(row), row['seed'], row['nominal_step'])
                found[key] = row
    return [(key, row) for key, row in sorted(found.items())]


def shadow_size(row, label):
    for entry in row.get('compaction_shadow', {}).get('entries', []):
        if entry['label'] == label:
            return sum(head['size_candidate'] for head in entry['heads'])
    return None


def mean_se(values):
    count = len(values)
    mean = sum(values) / count
    if count < 2:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (count - 1)
    return mean, math.sqrt(variance / count)


def series(rows, extract):
    points = {}
    for (task, family, arm, seed, steps), row in rows:
        value = extract(row)
        if value is not None:
            points.setdefault((task, family, arm, steps), []).append(value)
    curves = {}
    for (task, family, arm, steps), values in points.items():
        curves.setdefault((task, family, arm), []).append((steps, *mean_se(values)))
    return {key: sorted(curve) for key, curve in curves.items()}


def cumulative_tests(row):
    return row.get('classifier_perception_tests_train')


def draw(axis, curve, color, label, linestyle='-'):
    x, y, error = zip(*curve)
    axis.plot(x, y, color=color, linestyle=linestyle, marker='o', markersize=2.5, linewidth=1.3, label=label)
    if any(error):
        axis.fill_between(x, [a - b for a, b in zip(y, error)], [a + b for a, b in zip(y, error)],
                          color=color, alpha=.12, linewidth=0)


def validation_success(row):
    block = (row.get('evaluation_blocks') or {}).get('validation') or {}
    return block.get('success')


def panels(cost, success):
    chosen = [('size', lambda r: r.get('population_classifiers'), 'rules in population\n(macro, sum over heads)', None),
              ('knowledge', lambda r: r.get('knowledge'), 'knowledge\n' + BAND, (0, 1.02))]
    if success:
        chosen.append(('success', validation_success, 'held-out success\n(validation pairs)', (0, 1.02)))
    if cost:
        chosen.append(('cost', cumulative_tests, 'cumulative perception tests\n(training)', 'log'))
    return chosen


def figure(task, rows, mode, entries, cost, plt, success=False):
    families = [f for f in TITLES if any(k[0] == task and k[1] == f for k, _ in rows)]
    chosen = panels(cost, success)
    fig, axes = plt.subplots(len(chosen), len(families), sharex='col', squeeze=False,
                             figsize=(2.6 * len(families) + .8, 2.2 * len(chosen) + .6))
    mine = [(k, r) for k, r in rows if k[0] == task]
    curves = [series(mine, extract) for _, extract, _, _ in chosen]
    shadow = {label: series(mine, lambda r, l=label: shadow_size(r, l)) for label in entries} if mode == 'shadow' else {}
    for column, family in enumerate(families):
        arms = [a for a in ARMS if (task, family, a) in curves[0]] if mode == 'online' else ['none']
        for arm in arms:
            label, color = ARMS[arm] if mode == 'online' else ('actual population', ARMS[arm][1])
            for row, curve in enumerate(curves):
                if (task, family, arm) in curve:
                    draw(axes[row][column], curve[(task, family, arm)], color, label)
        for index, label in enumerate(entries if mode == 'shadow' else []):
            if (task, family, 'none') in shadow[label]:
                draw(axes[0][column], shadow[label][(task, family, 'none')], SHADOW_COLORS[index % len(SHADOW_COLORS)], SHADOW_LABELS.get(label, label), '--')
        axes[0][column].set_title(TITLES[family], fontsize=9)
        axes[0][column].set_xscale('log')
        for row, (_, _, _, scale) in enumerate(chosen):
            if scale == 'log':
                axes[row][column].set_yscale('log')
            elif scale:
                axes[row][column].set_ylim(*scale)
        axes[-1][column].set_xlabel('interactions (sum over heads)')
    for row, (_, _, ylabel, _) in enumerate(chosen):
        axes[row][0].set_ylabel(ylabel)
    handles = {}
    for axis in axes.ravel():
        for handle, label in zip(*axis.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    fig.legend(handles.values(), handles.keys(), loc='lower center', ncol=min(len(handles), 4), fontsize=8, frameon=False)
    fig.suptitle(task, fontsize=10)
    fig.tight_layout(rect=(0, .08 if len(handles) > 4 else .05, 1, .97))
    return fig


def render(rows, mode, output, formats, entries=SHADOW_ENTRIES, cost=False, success=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for task in sorted({key[0] for key, _ in rows}):
        fig = figure(task, rows, mode, entries, cost, plt, success)
        for suffix in formats:
            path = output / f'{mode}_{task}.{suffix}'
            fig.savefig(path, dpi=200)
            written.append(path)
        plt.close(fig)
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['online', 'shadow'], required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--format', default='png,pdf')
    parser.add_argument('--entries', default=','.join(SHADOW_ENTRIES))
    parser.add_argument('--cost', action='store_true')
    parser.add_argument('--success', action='store_true')
    parser.add_argument('roots', nargs='+')
    args = parser.parse_args()
    rows = load_rows(args.roots)
    if not rows:
        raise SystemExit('no rows found')
    for path in render(rows, args.mode, args.out, args.format.split(','), args.entries.split(','), args.cost, args.success):
        print(path)


if __name__ == '__main__':
    main()
