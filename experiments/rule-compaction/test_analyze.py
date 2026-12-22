import json
import tempfile
import unittest
from pathlib import Path

import analyze


def write_run(root, arm, seed, population, tests, success, charged=None):
    agent = 'acs2er' if arm == 'none' else 'acs2er_compacting'
    rows = []
    for index, value in enumerate(success):
        row = dict(task='maze5', agent=agent, arm=arm, seed=seed, nominal_step=1000 * (index + 1), knowledge=1.0,
                   population_classifiers=population, classifier_perception_tests_train=tests,
                   evaluation_blocks=dict(test=dict(success=value)))
        if charged is not None:
            audit = dict(coverage_loss=0.0, max_value_change=2.0, greedy_change_fraction=0.5,
                         verdict=dict(accepted=index == 0))
            row['compaction'] = dict(records_omitted=0, removed_applied=7, reductions=2, applied=1,
                                     work=dict(charged=charged),
                                     records=[dict(audit=audit, restoration=dict(removed=4, restored=index))])
        rows.append(row)
    directory = Path(root) / f'{arm}_{seed}'
    directory.mkdir(parents=True)
    (directory / 'rows.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    (directory / 'completion.json').write_text(json.dumps(dict(exit_code=0, rows_seen=len(rows),
                                                               rows_expected=len(rows))))


class AnalyzeTest(unittest.TestCase):
    def test_pairs_seeds_with_the_reference_from_another_root(self):
        with tempfile.TemporaryDirectory() as reference, tempfile.TemporaryDirectory() as grid:
            for seed, base in ((42, 0.5), (43, 0.3)):
                write_run(reference, 'none', seed, 100, 1000, [0.0, base])
                write_run(grid, 'mature_subsumption_reliability_070', seed, 40, 500, [0.0, base - 0.1], charged=100)
            runs = analyze.load_runs([reference, grid], 'test')
            cell = analyze.summarize(runs)[0]
            with self.assertRaises(ValueError):
                analyze.summarize(analyze.load_runs([grid], 'test'))
        self.assertEqual((cell['arm'], cell['seeds']), ('mature_subsumption_reliability_070', 2))
        self.assertAlmostEqual(cell['d_success_final'], -0.1)
        self.assertAlmostEqual(cell['d_success_mean'], -0.05)
        self.assertAlmostEqual(cell['cost_ratio'], 0.6)
        self.assertAlmostEqual(cell['population_ratio'], 0.4)
        self.assertEqual((cell['audits'], cell['audits_violated'], cell['restored_share']), (2, 1, 0.125))
        self.assertFalse(cell['helps'])
        self.assertTrue(analyze.helps(dict(cell, d_success_final=-0.005, d_success_mean=0.0)))

    def test_interval_uses_the_student_quantile(self):
        mean, low, high = analyze.interval([1.0, 2.0, 3.0])
        self.assertAlmostEqual(mean, 2.0)
        self.assertAlmostEqual(high - mean, 4.302653 / 3 ** 0.5)
        self.assertAlmostEqual(mean - low, high - mean)


if __name__ == '__main__':
    unittest.main()
