import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from grid_launch import allocation_details

JOB = Path(__file__).with_name('grid_job.sh')


class AllocationDetailsTest(unittest.TestCase):
    def test_retries_transient_controller_errors(self):
        calls, pauses = [], []

        def flaky(command, text):
            calls.append(command)
            if len(calls) < 3:
                raise subprocess.CalledProcessError(1, command)
            return 'JobId=1'

        self.assertEqual(allocation_details('1_0', execute=flaky, sleep=pauses.append), 'JobId=1')
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(pauses), 2)

    def test_gives_up_after_the_last_attempt(self):
        def broken(command, text):
            raise subprocess.CalledProcessError(1, command)

        with self.assertRaises(subprocess.CalledProcessError):
            allocation_details('1_0', attempts=4, execute=broken, sleep=lambda _: None)


class JobScriptTest(unittest.TestCase):
    def run_job(self, srun_body):
        directory = Path(tempfile.mkdtemp())
        (directory / 'bin').mkdir()
        (directory / 'root/logs').mkdir(parents=True)
        (directory / 'operations').mkdir()
        (directory / 'operations/grid_failure.py').write_text(
            "import pathlib, sys\npathlib.Path(sys.argv[1], 'failure').touch()\n")
        srun = directory / 'bin/srun'
        srun.write_text('#!/bin/bash\necho >> "$CALLS"\n' + srun_body + '\n')
        srun.chmod(0o755)
        environment = dict(os.environ, PATH=f"{directory / 'bin'}:{os.environ['PATH']}", CALLS=str(directory / 'calls'),
                           SLURM_JOB_PARTITION='lem-cpu-normal', SLURM_JOB_ID='7', SLURM_ARRAY_TASK_ID='0',
                           GRID_LAUNCH_PAUSE='0')
        result = subprocess.run(['bash', str(JOB), str(directory / 'operations'), str(directory / 'root'), 'a.json'],
                                env=environment)
        calls = len((directory / 'calls').read_text().splitlines())
        return result.returncode, calls, (directory / 'root/failure').exists()

    def test_retries_srun_until_the_launcher_starts(self):
        body = 'test "$(wc -l < "$CALLS")" -ge 2 || exit 1\ntouch "$GRID_LAUNCH_MARKER"'
        self.assertEqual(self.run_job(body), (0, 2, False))

    def test_does_not_rerun_a_launcher_that_failed(self):
        self.assertEqual(self.run_job('touch "$GRID_LAUNCH_MARKER"\nexit 1'), (1, 1, True))

    def test_stops_after_three_failed_srun_attempts(self):
        self.assertEqual(self.run_job('exit 1'), (1, 3, True))


if __name__ == '__main__':
    unittest.main()
