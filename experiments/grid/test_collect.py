import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hashlib

from collect import compaction_arguments, complete_rows, interval_cost, named_row, outside_repository, run, shadow_arguments, validate_row


class CollectionTests(unittest.TestCase):
    def test_incomplete_tail_is_reported_without_changing_raw_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            raw = b'{"step": 1}\n{"step": '
            path.write_bytes(raw)
            self.assertEqual(complete_rows(path), ([{"step": 1}], True))
            self.assertEqual(path.read_bytes(), raw)
            path.write_bytes(b'{"step": 1}\ninvalid\n')
            with self.assertRaises(json.JSONDecodeError):
                complete_rows(path)

    def test_valid_but_unterminated_tail_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text('{"step": 1}')
            self.assertEqual(complete_rows(path), ([], True))

    def test_repository_guard_catches_symlinks_and_worktrees(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            repo.mkdir()
            (repo / ".git").write_text("gitdir: /elsewhere")
            alias = root / "alias"
            alias.symlink_to(repo, target_is_directory=True)
            with self.assertRaises(ValueError):
                outside_repository(alias / "new" / "output")
            self.assertEqual(outside_repository(root / "safe"), (root / "safe").resolve())

    def test_cpu_interpolation_separates_sleep_from_compute(self):
        samples = [(0, 0), (2, 2), (4, 2), (6, 4)]
        cost = interval_cost(samples, 6, 4, 2)
        self.assertEqual(cost["train_cpu_seconds_estimate"], 2)
        self.assertEqual(cost["eval_cpu_seconds_estimate"], 2)

    def test_named_control_keeps_binary_rows_and_checksums_the_annotated_copy(self):
        from grid_attempts import verify_artifacts
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            config=dict(id='maze4_control',task='maze4',cap=5,pool='full',row_pool='full',
                        encoding='coordinates',targets=[1],row_arm='her_values_p2of3')
            manifest=dict(configurations=[config],agents=['her_values','acs2er'],pilot_seed=42,
                          first_row_timeout_seconds=3,process_timeout_seconds=5)
            path=root/'manifest.json'
            path.write_text(json.dumps(manifest))
            row=dict(agent='her_values',wall_seconds_train=0.001,wall_seconds_eval=0.001,nominal_step=1,knowledge=0.5)
            binary=root/'writer'
            binary.write_text('#!/usr/bin/env python3\nimport sys,json\nfrom pathlib import Path\n'
                              'Path(sys.argv[sys.argv.index("--out")+1]).write_text('+repr(json.dumps(row)+'\n')+')\n')
            binary.chmod(0o755)
            args=argparse.Namespace(manifest=path,binary=binary,index=0,commit='a'*40,output=root/'done',sample_interval=0.001)
            with patch.dict('os.environ',{'SLURM_JOB_PARTITION':'lem-cpu-normal'}), \
                    patch('collect.process_sample',return_value=(0.0,0)), patch('collect.validate_row'), \
                    contextlib.redirect_stdout(io.StringIO()):
                run(args)
            directory=next(args.output.iterdir())
            raw=(directory/'binary-rows.jsonl').read_bytes()
            named=json.loads((directory/'rows.jsonl').read_text())
            self.assertEqual(named,dict(row,arm='her_values_p2of3'))
            self.assertEqual(json.loads(raw),row)
            completion=json.loads((directory/'completion.json').read_text())
            self.assertEqual(set(completion['sha256']),{'rows.jsonl','binary-rows.jsonl','resources.jsonl','cpu_samples.csv','launch.json'})
            verify_artifacts(directory,completion)
            self.assertEqual((directory/'binary-rows.jsonl').read_bytes(),raw)
            (directory/'binary-rows.jsonl').write_bytes(raw+b' ')
            with self.assertRaises(ValueError): verify_artifacts(directory,completion)
        self.assertEqual(named_row(row,{}),row)
        with self.assertRaises(ValueError): named_row(dict(row,arm='unexpected'),{})
        with self.assertRaises(ValueError): named_row(row,dict(row_arm=''))

    def test_provenance_pool_seed_and_budget_are_enforced(self):
        config = {"task": "maze4", "cap": 5, "row_pool": "full", "encoding": "coordinates"}
        row = {"schema": 2, "commit": "a" * 40, "source_state": "clean", "task": "maze4",
               "cap": 5, "agent": "acs2er", "seed": 42, "nominal_step": 1000,
               "starts": None, "goal_pool": "full", "goal_encoding": "coordinates",
               "evaluated_policy": "greedy_change_anticipating_population", "host": "node",
               "cpu_model": "cpu", "actual_steps": 1004, "online_updates": 0,
               "replay_updates": 3009, "preset": {"replay_updates_per_step": 3}}
        validate_row(row, config, "acs2er", 42, "a" * 40, 1000)
        for key, value in (("commit", "b" * 40), ("source_state", "dirty"), ("seed", 43),
                           ("goal_pool", "restricted"), ("cpu_model", "unknown"),
                           ("nominal_step", 999), ("actual_steps", 1005), ("replay_updates", 3012)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_row(dict(row, **{key: value}), config, "acs2er", 42, "a" * 40, 1000)
        bit_config = dict(config, task="bitflip8", row_task="bitflipping", encoding="bits")
        bit_row = dict(row, task="bitflipping", goal_encoding="bits",
                       preset={"replay_updates_per_step": 3, "number_of_possible_actions": 8})
        validate_row(bit_row, bit_config, "acs2er", 42, "a" * 40, 1000)
        bit_row["preset"]["number_of_possible_actions"] = 16
        with self.assertRaises(ValueError):
            validate_row(bit_row, bit_config, "acs2er", 42, "a" * 40, 1000)

    def test_exited_writer_is_drained_and_missing_row_process_is_stopped(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"id": "test", "task": "maze4", "cap": 5, "pool": "full",
                      "row_pool": "full", "encoding": "coordinates", "targets": [1]}
            manifest = {"configurations": [config], "agents": ["acs2", "acs2er"], "pilot_seed": 42,
                        "first_row_timeout_seconds": 3, "process_timeout_seconds": 5}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            binary = root / "writer"
            binary.write_text("#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\n"
                              "Path(sys.argv[-1]).write_text('{}\\n')\n")
            binary.chmod(0o755)
            args = argparse.Namespace(manifest=path, binary=binary, index=0, commit="a" * 40,
                                      output=root / "done", sample_interval=0.001)
            row = {"wall_seconds_train": 0.001, "wall_seconds_eval": 0.001, "nominal_step": 1}
            with patch.dict("os.environ", {"SLURM_JOB_PARTITION": "lem-cpu-normal"}), \
                    patch("collect.process_sample", return_value=(0.0, 0)), \
                    patch("collect.validate_row"), patch("collect.json.loads", side_effect=[manifest, row]), \
                    contextlib.redirect_stdout(io.StringIO()):
                run(args)
            completion = json.loads(next(args.output.glob("*/completion.json")).read_text())
            self.assertEqual(completion["rows_seen"], 1)
            self.assertEqual(completion["exit_code"], 0)
            manifest["first_row_timeout_seconds"] = 0.2
            path.write_text(json.dumps(manifest))
            binary.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(10)\n")
            args.output = root / "timeout"
            with patch.dict("os.environ", {"SLURM_JOB_PARTITION": "lem-cpu-normal"}), \
                    patch("collect.process_sample", return_value=(0.0, 0)), self.assertRaises(SystemExit):
                run(args)
            completion = json.loads(next(args.output.glob("*/completion.json")).read_text())
            self.assertIn("first row deadline", completion["failure"])
            self.assertLess(completion["elapsed_seconds"], 2)
            self.assertNotEqual(completion["exit_code"], 0)


class ShadowPassThroughTests(unittest.TestCase):
    SPECIFICATION = "specifications/shadow_all_operators.json"

    def repository(self, root):
        repository = root / "clone"
        (repository / "specifications").mkdir(parents=True)
        (repository / self.SPECIFICATION).write_bytes(b'{"entries": []}\n')
        return repository, hashlib.sha256(b'{"entries": []}\n').hexdigest()

    def test_the_registered_specification_resolves_inside_the_clone_and_its_hash_is_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository, digest = self.repository(Path(temporary))
            settings = {"compaction_shadow": self.SPECIFICATION, "compaction_shadow_sha256": digest}
            self.assertEqual(shadow_arguments(settings, repository),
                             ["--compaction-shadow", str((repository / self.SPECIFICATION).resolve())])
            self.assertEqual(shadow_arguments({"temperature": 24}, repository), [])
            self.assertEqual(shadow_arguments({}, None), [])
            for changed in (dict(settings, compaction_shadow_sha256="0" * 64),
                            {"compaction_shadow": self.SPECIFICATION},
                            dict(settings, compaction_shadow="../outside.json"),
                            dict(settings, compaction_shadow=str(repository / self.SPECIFICATION)),
                            dict(settings, compaction_shadow="specifications/missing.json")):
                with self.subTest(settings=changed), self.assertRaises(ValueError):
                    shadow_arguments(changed, repository)
            with self.assertRaises(ValueError):
                shadow_arguments(settings, None)
            (repository / self.SPECIFICATION).write_bytes(b'{"entries": [1]}\n')
            with self.assertRaises(ValueError):
                shadow_arguments(settings, repository)

    def test_the_command_carries_one_agent_the_temperature_and_the_shadow_specification(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository, digest = self.repository(root)
            config = {"id": "test", "task": "maze4", "cap": 5, "pool": "full", "row_pool": "full",
                      "encoding": "coordinates", "targets": [1], "protocol": "maze-pairs-v1",
                      "evaluation_blocks": ["validation"],
                      "agent_settings": {"acs2vcp_k2": {"compaction_shadow": self.SPECIFICATION,
                                                        "compaction_shadow_sha256": digest, "temperature": 24},
                                         "acs2vcp_k2_uniform": {"compaction_shadow": self.SPECIFICATION,
                                                                "compaction_shadow_sha256": digest}}}
            binary = root / "writer"
            row = json.dumps({"wall_seconds_train": 0.001, "wall_seconds_eval": 0.001, "nominal_step": 1})
            binary.write_text("#!/usr/bin/env python3\nimport json, sys\nfrom pathlib import Path\n"
                              "out = Path(sys.argv[sys.argv.index('--out') + 1])\n"
                              "out.with_name('argv.json').write_text(json.dumps(sys.argv[1:]))\n"
                              "out.write_text(" + repr(row + "\n") + ")\n")
            binary.chmod(0o755)
            manifest = {"configurations": [config], "agents": ["acs2vcp_k2", "acs2vcp_k2_uniform"],
                        "pilot_seed": 42, "first_row_timeout_seconds": 3, "process_timeout_seconds": 5}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            seen = {}
            for index, agent in enumerate(manifest["agents"]):
                args = argparse.Namespace(manifest=path, binary=binary, index=index, commit="a" * 40,
                                          output=root / ("out-" + agent), sample_interval=0.001,
                                          repository=str(repository))
                with patch.dict("os.environ", {"SLURM_JOB_PARTITION": "lem-cpu-normal"}), \
                        patch("collect.process_sample", return_value=(0.0, 0)), patch("collect.validate_row"), \
                        contextlib.redirect_stdout(io.StringIO()):
                    run(args)
                seen[agent] = json.loads(next(args.output.glob("*/argv.json")).read_text())
            specification = str((repository / self.SPECIFICATION).resolve())
            for agent, argv in seen.items():
                self.assertEqual(argv[argv.index("--agents") + 1], agent)
                self.assertEqual(argv[argv.index("--compaction-shadow") + 1], specification)
                self.assertEqual(argv[argv.index("--protocol") + 1], "maze-pairs-v1")
                self.assertEqual(argv[argv.index("--evaluation-blocks") + 1], "validation")
            self.assertEqual(seen["acs2vcp_k2"][seen["acs2vcp_k2"].index("--vcp-temperature") + 1], "24")
            self.assertNotIn("--vcp-temperature", seen["acs2vcp_k2_uniform"])


class CompactionPassThroughTests(unittest.TestCase):
    SPECIFICATION = "specifications/online_mature_subsumption_periodic.json"

    def test_the_registered_specification_resolves_inside_the_clone_and_its_hash_is_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary) / "clone"
            (repository / "specifications").mkdir(parents=True)
            (repository / self.SPECIFICATION).write_bytes(b'{"mode": "apply"}\n')
            settings = {"compaction": self.SPECIFICATION,
                        "compaction_sha256": hashlib.sha256(b'{"mode": "apply"}\n').hexdigest()}
            self.assertEqual(compaction_arguments(settings, repository),
                             ["--compaction", str((repository / self.SPECIFICATION).resolve())])
            self.assertEqual(compaction_arguments({"temperature": 24}, repository), [])
            self.assertEqual(compaction_arguments({}, None), [])
            for changed in (dict(settings, compaction_sha256="0" * 64),
                            {"compaction": self.SPECIFICATION},
                            dict(settings, compaction="../outside.json"),
                            dict(settings, compaction=str(repository / self.SPECIFICATION)),
                            dict(settings, compaction="specifications/missing.json")):
                with self.subTest(settings=changed), self.assertRaises(ValueError):
                    compaction_arguments(changed, repository)
            with self.assertRaises(ValueError):
                compaction_arguments(settings, None)
            (repository / self.SPECIFICATION).write_bytes(b'{"mode": "off"}\n')
            with self.assertRaises(ValueError):
                compaction_arguments(settings, repository)

    def test_the_command_carries_the_compaction_flag_only_for_the_compacting_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = root / "clone"
            (repository / "specifications").mkdir(parents=True)
            (repository / self.SPECIFICATION).write_bytes(b'{"mode": "apply"}\n')
            digest = hashlib.sha256(b'{"mode": "apply"}\n').hexdigest()
            config = {"id": "test_cracs", "task": "maze4", "cap": 5, "pool": "full", "row_pool": "full",
                      "encoding": "coordinates", "targets": [1], "protocol": "maze-pairs-v1",
                      "evaluation_blocks": ["validation"],
                      "agent_settings": {"acs2vcp_k2_compacting": {"compaction": self.SPECIFICATION,
                                                                   "compaction_sha256": digest, "temperature": 24},
                                         "acs2vcp_k2": {"temperature": 24}}}
            binary = root / "writer"
            row = json.dumps({"wall_seconds_train": 0.001, "wall_seconds_eval": 0.001, "nominal_step": 1})
            binary.write_text("#!/usr/bin/env python3\nimport json, sys\nfrom pathlib import Path\n"
                              "out = Path(sys.argv[sys.argv.index('--out') + 1])\n"
                              "out.with_name('argv.json').write_text(json.dumps(sys.argv[1:]))\n"
                              "out.write_text(" + repr(row + "\n") + ")\n")
            binary.chmod(0o755)
            manifest = {"configurations": [config], "agents": ["acs2vcp_k2_compacting", "acs2vcp_k2"],
                        "pilot_seed": 42, "first_row_timeout_seconds": 3, "process_timeout_seconds": 5}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            seen = {}
            for index, agent in enumerate(manifest["agents"]):
                args = argparse.Namespace(manifest=path, binary=binary, index=index, commit="a" * 40,
                                          output=root / ("out-" + agent), sample_interval=0.001,
                                          repository=str(repository))
                with patch.dict("os.environ", {"SLURM_JOB_PARTITION": "lem-cpu-normal"}), \
                        patch("collect.process_sample", return_value=(0.0, 0)), patch("collect.validate_row"), \
                        contextlib.redirect_stdout(io.StringIO()):
                    run(args)
                seen[agent] = json.loads(next(args.output.glob("*/argv.json")).read_text())
            argv = seen["acs2vcp_k2_compacting"]
            self.assertEqual(argv[argv.index("--agents") + 1], "acs2vcp_k2_compacting")
            self.assertEqual(argv[argv.index("--compaction") + 1], str((repository / self.SPECIFICATION).resolve()))
            self.assertEqual(argv[argv.index("--vcp-temperature") + 1], "24")
            self.assertNotIn("--compaction", seen["acs2vcp_k2"])


if __name__ == "__main__":
    unittest.main()
