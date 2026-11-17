"""Actor distributions and teacher labels remain independent across encodings."""

import copy
import torch
from main.learn.distillation import LabeledPolicy
from main.network.policy import prepare_replay
from main.distill import terms, sample_round
from main.tests.journeys import Journey, learner
from main.data.shards import RunShards


class Teachers:
    identity = {"fake-public-teacher": "v1"}

    def __init__(self):
        self.routes = []

    def score(self, character, frame, *, fight):
        self.routes.append((character, fight))
        c = frame["legal"]["candidates"]
        logs = torch.arange(len(c), dtype=torch.float32).log_softmax(0)
        return {
            candidate["candidate_ref"]: float(logs[i]) for i, candidate in enumerate(c)
        }


def test_student_actions_and_labels_are_independent(tmp_path):
    student = learner()
    teachers = Teachers()
    sampled = sample_round(
        student,
        teachers,
        {"Defect": ["train-a", "train-b"]},
        tmp_path,
        2,
        workers=1,
        engine_factory=Journey,
    )
    assert sampled["run"]["written"] == 2 and sampled["student_value"]["written"] == 1
    shards = RunShards(tmp_path / "run")
    runs = list(
        shards.runs([name for window in shards.window_names() for name in window])
    )
    assert {r["behavior"] for r in runs} == {"source", "student"}
    assert any(fight for _, fight in teachers.routes)
    assert any(not fight for _, fight in teachers.routes)
    for run in runs:
        for macro in run["macros"]:
            for step in macro.get("steps", []):
                if len(step["frame"]["legal"]["candidates"]) > 1:
                    assert "teacher_log_probs" in step and "log_probs" in step


def test_value_held_skips_teacher_labels(tmp_path):
    class NoScores(Teachers):
        def score(self, *args, **kwargs):
            raise AssertionError("Student value validation does not need KD labels")

    sampled = sample_round(
        learner(),
        NoScores(),
        {"Defect": ["value-held"]},
        tmp_path,
        1,
        student_only=True,
        greedy_fights=True,
        engine_factory=Journey,
    )
    assert sampled["student_value"]["written"] == 1
    shards = RunShards(tmp_path / "student-value")
    runs = list(shards.runs([n for window in shards.window_names() for n in window]))
    assert len(runs) == 1
    for macro in runs[0]["macros"]:
        for step in macro.get("steps", []):
            assert step.get("teacher_log_probs") is None


def test_kd_uses_teacher_target_not_behavior_temperature():
    student = learner()
    engine = Journey()
    frame = engine.reset("Defect", "x", 9)
    candidates = frame["legal"]["candidates"]
    n = len(candidates)
    target = torch.arange(n, dtype=torch.float32).log_softmax(0)
    step = dict(
        frame=frame,
        candidate_ref=candidates[0]["candidate_ref"],
        log_probs=[-100.0] * n,
        teacher_log_probs=target.tolist(),
    )
    prepared = prepare_replay(student.vocabulary, [[step]])
    logits = torch.zeros_like(prepared.reference)
    a = terms(logits, prepared, torch.tensor([0.3]))[0]
    b = terms(logits, prepared, torch.tensor([0.7]))[0]
    torch.testing.assert_close(a, b)
    assert a.item() > 0


def test_two_round_distillation_saves_value_and_resumes_without_new_games(
    tmp_path, monkeypatch
):
    import json
    import math
    from dataclasses import asdict
    from types import SimpleNamespace
    import main.distill as module
    from main.network.config import ModelConfig, TrainConfig
    from main.learn.trainer import Learner
    from main.play.rollout import policy_digest

    class Source:
        def __init__(self, *args, **kwargs):
            pass

        def score(self, frames):
            return [
                {
                    c["candidate_ref"]: -math.log(len(f["legal"]["candidates"]))
                    for c in f["legal"]["candidates"]
                }
                for f in frames
            ]

        def close(self):
            pass

    monkeypatch.setattr(module, "FrozenTeacher", Source)
    monkeypatch.setattr(module, "CliEngine", Journey)
    backup = tmp_path / "backup"
    backup.mkdir()
    (backup / "backup.json").write_text(
        json.dumps(
            {
                "files": {
                    f"models/{n}/weights.pt": {"sha256": n}
                    for n in ("defect-best", "all-outside", "all-fight")
                }
            }
        )
    )
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            dict(
                model=asdict(ModelConfig.tiny()),
                training=asdict(
                    TrainConfig(
                        optimizer="adamw",
                        precision="no",
                        loader_workers=0,
                        logical_batch_size=8,
                        microbatch_size=8,
                        bootstrap_warmup_updates=0,
                    )
                ),
            )
        )
    )
    args = SimpleNamespace(
        output=str(tmp_path / "output"),
        checkpoints=str(tmp_path / "policies"),
        profile=str(profile),
        ascension=9,
        teachers=str(backup),
        seed_root="distill-unit",
        characters=["Defect"],
        runs=2,
        held_runs=2,
        workers=1,
        device="cpu",
        seed=0,
        exclude_seeds=[],
        rounds=2,
    )
    result = module.run(args)
    assert result["automatic_rl"] is False
    restored, manifest = Learner.load(tmp_path / "policies/round-0002", "cpu")
    assert restored.model.value_steps > 0
    assert manifest["progress"]["value_gate"]["student"] is True
    assert manifest["progress"]["value_gate"]["policy_digest"] == policy_digest(
        restored.model
    )
    before = policy_digest(restored.model)
    monkeypatch.setattr(
        module,
        "CliEngine",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected engine")),
    )
    module.run(args)
    again, _ = Learner.load(tmp_path / "policies/round-0002", "cpu")
    assert policy_digest(again.model) == before


def test_teacher_microbatcher_preserves_request_candidate_order():
    from main.learn.teachers import FrozenTeacher
    import queue, threading
    from concurrent.futures import ThreadPoolExecutor

    source = FrozenTeacher.__new__(FrozenTeacher)
    source.timeout = 2
    source.requests = queue.Queue()
    calls = []

    def scored(frames):
        calls.append(len(frames))
        return [{"frame": f["id"]} for f in frames]

    source._score = scored
    thread = threading.Thread(target=source._serve, daemon=True)
    thread.start()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(source.score, [{"id": i}]) for i in range(8)]
        results = [future.result(timeout=3) for future in futures]
    source.requests.put(None)
    thread.join(3)
    assert results == [[{"frame": i}] for i in range(8)]
    assert sum(calls) == 8 and max(calls) > 1
