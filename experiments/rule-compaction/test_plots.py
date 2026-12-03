import json
import tempfile
import unittest
from pathlib import Path

import plots


def spec(kind):
    return {'operators': [{'kind': kind, 'guarded': False if kind == 'cracs_subsumption' else True}]}


def row(agent, seed, steps, size, knowledge, compaction=None, shadow=None):
    result = {'agent': agent, 'task': 'maze4', 'seed': seed, 'actual_steps': steps + seed, 'nominal_step': steps,
              'population_classifiers': size, 'knowledge': knowledge, 'classifier_perception_tests_train': steps * 10,
              'agent_parameters': {'compaction': compaction} if compaction else {}}
    if shadow:
        result['compaction_shadow'] = {'entries': [
            {'label': 'cracs_subsumption_blind', 'heads': [{'size_candidate': shadow}, {'size_candidate': shadow}]}]}
    return result


def write(root, name, rows):
    directory = Path(root) / 'results' / name
    directory.mkdir(parents=True)
    (directory / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


class PlotsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = self.temp.name
        for agent in ['acs2', 'acs2er']:
            for seed, bonus in [(42, 0), (43, 10)]:
                write(root, f'm_{agent}_s{seed}', [row(agent, seed, s, 100 + bonus + s, .1 * i, shadow=50)
                                                   for i, s in enumerate([10, 100, 1000], 1)])
                write(root, f'm_{agent}_compacting_s{seed}', [
                    row(agent + '_compacting', seed, s, 50 + bonus, .1 * i, spec('cracs_subsumption'))
                    for i, s in enumerate([10, 100, 1000], 1)])

    def tearDown(self):
        self.temp.cleanup()

    def test_online_means(self):
        rows = plots.load_rows([self.temp.name])
        self.assertEqual(len(rows), 24)
        size = plots.series(rows, lambda r: r.get('population_classifiers'))
        self.assertEqual(size[('maze4', 'acs2', 'none')][0], (10, 115.0, 5.0))
        self.assertEqual(size[('maze4', 'acs2er', 'cracs_blind')][2][:2], (1000, 55.0))

    def test_shadow_sum_over_heads(self):
        rows = plots.load_rows([self.temp.name])
        shadow = plots.series(rows, lambda r: plots.shadow_size(r, 'cracs_subsumption_blind'))
        self.assertEqual(shadow[('maze4', 'acs2', 'none')][0][1], 100.0)

    def test_render(self):
        rows = plots.load_rows([self.temp.name])
        with tempfile.TemporaryDirectory() as out:
            for mode in ['online', 'shadow']:
                paths = plots.render(rows, mode, out, ['png'], ['cracs_subsumption_blind'], cost=True, success=True)
                self.assertTrue(all(p.exists() for p in paths))


if __name__ == '__main__':
    unittest.main()
