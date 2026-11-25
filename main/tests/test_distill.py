"""Actor distributions and teacher labels remain independent across encodings."""

import copy
from concurrent.futures import ThreadPoolExecutor
import pytest
import torch
from main.learn.distillation import LabeledPolicy, StudentBatches
from main.network.policy import Choice, SessionPolicy, prepare_replay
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


@pytest.mark.parametrize("cleaned_frames", [False, True])
def test_student_batch_preserves_each_request_temperature_and_candidate_order(cleaned_frames):
    from main.encoding.frames import clean_frame

    student = learner()
    student.model.eval()
    frame = Journey().reset("Defect", "batch", 9)
    if cleaned_frames:
        frame = clean_frame(frame)
    reversed_frame = copy.deepcopy(frame)
    reversed_frame["legal"]["candidates"].reverse()
    jobs = [(frame, 0.3), (reversed_frame, 0.7)]
    with torch.inference_mode():
        expected = [
            SessionPolicy(student.model, student.vocabulary)
            .choose(f, sample=True, temperature=t)
            .log_probs
            for f, t in jobs
        ]
    with (
        StudentBatches(student.model, student.vocabulary, cleaned_frames=cleaned_frames) as broker,
        ThreadPoolExecutor(2) as pool,
    ):
        pending = [
            pool.submit(broker.choose, f, sample=True, temperature=t) for f, t in jobs
        ]
        for (frame, _), future, logs in zip(jobs, pending, expected, strict=True):
            result = future.result()
            refs = [
                candidate["candidate_ref"] for candidate in frame["legal"]["candidates"]
            ]
            torch.testing.assert_close(
                torch.tensor(result.log_probs), torch.tensor(logs)
            )
            assert result.log_prob == result.log_probs[refs.index(result.candidate_ref)]


def test_student_rebuilds_partial_tables_after_failed_unpack(monkeypatch):
    from main.play import wire

    student = learner()
    student.model.eval()
    frame = Journey().reset("Defect", "recover-student", 9)
    choose = dict(sample=True, temperature=1.0)
    with torch.inference_mode():
        expected = SessionPolicy(student.model, student.vocabulary).choose(frame, **choose)
    with StudentBatches(student.model, student.vocabulary) as broker:
        def fail_unpack(*args):
            raise ValueError("incomplete input")

        with monkeypatch.context() as patch:
            patch.setattr(wire, "unpack", fail_unpack)
            with pytest.raises(ValueError, match="incomplete input"):
                broker.choose(frame, **choose)
        assert broker.sent is broker.tables is None
        for _ in range(2):
            result = broker.choose(frame, **choose)
            torch.testing.assert_close(torch.tensor(result.log_probs), torch.tensor(expected.log_probs))
        assert broker.tables is not None
        with monkeypatch.context() as patch:
            patch.setattr(wire, "PROGRAM_ROWS", 0)
            result = broker.choose(frame, **choose)
            torch.testing.assert_close(torch.tensor(result.log_probs), torch.tensor(expected.log_probs))
    assert broker.sent is broker.tables is None


def test_overlap_submits_teacher_before_student_but_waits_for_labels():
    student = learner()
    frame = Journey().reset("Defect", "overlap", 9)
    refs = [candidate["candidate_ref"] for candidate in frame["legal"]["candidates"]]
    events = []

    class Teacher:
        def defer(self, character, received, *, fight):
            assert (character, fight, received) == ("Defect", True, frame)
            events.append("submit")

            def wait():
                events.append("wait")
                return dict(zip(reversed(refs), reversed(range(len(refs)))))

            return wait

    class Student:
        def choose(self, received, *, sample, temperature):
            assert received is frame and sample and temperature == 0.7
            events.append("choose")
            return Choice(refs[-1], log_probs=[-2.0] * len(refs))

    policy = LabeledPolicy(
        student.model,
        student.vocabulary,
        Teacher(),
        "Defect",
        student=True,
        student_batches=Student(),
        overlap_teacher=True,
    )
    policy.set_fight(True)
    result = policy.choose(frame, sample=True, temperature=0.7)
    assert events == ["submit", "choose", "wait"]
    assert result.candidate_ref == refs[-1]
    assert result.log_probs == [-2.0] * len(refs)
    assert result.teacher_log_probs == list(range(len(refs)))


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


def test_fool_self_play_warms_both_heads_with_the_backbone_fixed(tmp_path):
    from main.learn.value import Values
    from main.learn.segments import RETURNS

    student = learner()
    teachers = Teachers()
    sample_round(student, teachers, {"Fool": ["warmup"]}, tmp_path, 1,
                 student_only=True, unlabelled_student=True, private_value=True,
                 engine_factory=Journey)
    assert not teachers.routes
    wave = RunShards(tmp_path / "student-value")
    values = Values(tmp_path / "values.pt", student.model, student.config, "cpu")
    original = {k: p.detach().clone() for k, p in student.model.named_parameters()}
    result = values.fit(wave, student.vocabulary, {r["run_id"]: RETURNS[r["outcome"]] for r in wave.rows})
    counts = result["decisions_by_phase"]
    assert min(counts.values()) > 0 and sum(counts.values()) == result["decisions"]
    changed = {k for k, p in student.model.named_parameters() if not torch.equal(p.detach(), original[k])}
    assert all(k.startswith("value_head.") for k in changed)
    for phase in ("combat", "outside"):
        assert any(k.startswith(f"value_head.{phase}.") for k in changed)


def test_teacher_only_wave_executes_even_and_odd_seeds_with_teacher(tmp_path):
    model = learner()
    teachers = Teachers()
    seeds = {"Defect": ["teacher-a", "teacher-b"]}
    arguments = dict(engine_factory=Journey, workers=1)
    summary = sample_round(model, teachers, seeds, tmp_path, 2, source_only=True, **arguments)
    assert summary["identity"]["source_only"] is True
    assert summary["run"]["written"] == 2
    assert summary["student_value"]["written"] == 0
    shards = RunShards(tmp_path / "run")
    runs = list(shards.runs([n for window in shards.window_names() for n in window]))
    assert {run["behavior"] for run in runs} == {"source"}
    assert {run["seed"] for run in runs} == set(seeds["Defect"])
    assert sample_round(model, teachers, seeds, tmp_path, 2, source_only=True, **arguments) == summary
    with pytest.raises(ValueError, match="Cached distillation data"):
        sample_round(model, teachers, seeds, tmp_path, 2, **arguments)


@pytest.mark.parametrize("greedy_teacher", [False, True])
def test_source_wave_resume_samples_only_missing_games(tmp_path, greedy_teacher):
    student = learner()
    teachers = Teachers()
    seeds = {"Defect": ["finished", "pending"]}
    started = 0

    def interrupt():
        nonlocal started
        started += 1
        if started == 2:
            raise RuntimeError("interrupted second game")
        return Journey()

    with pytest.raises(RuntimeError, match="interrupted second game"):
        sample_round(student, teachers, seeds, tmp_path, 1, engine_factory=interrupt, greedy_teacher=greedy_teacher)
    started = 0
    with pytest.raises(ValueError, match="different policy/source/seed identity"):
        sample_round(student, teachers, seeds, tmp_path, 1, engine_factory=interrupt, greedy_teacher=not greedy_teacher)
    (tmp_path / "student-value" / "index.jsonl.gz").write_bytes(b"")
    summary = sample_round(
        student, teachers, seeds, tmp_path, 1, engine_factory=interrupt, greedy_teacher=greedy_teacher
    )
    assert started == 1
    assert summary["run"]["written"] == 2 and summary["run"]["resumed"] == 1


def test_failed_game_is_skipped_and_mixed_wave_recovers(tmp_path):
    student = learner()
    teachers = Teachers()
    seeds = {"Defect": ["broken", "student", "source"]}
    launched = 0

    def engine():
        nonlocal launched
        launched += 1
        if launched == 1:
            raise OSError("engine exited")
        return Journey()

    summary = sample_round(student, teachers, seeds, tmp_path, 2, engine_factory=engine)
    assert launched == 3
    assert summary["run"]["failed"] == {"engine_start: engine exited": 1}
    assert summary["run"]["written"] == 2
    assert summary["student_value"]["written"] == 1

    (tmp_path / "summary.json").unlink()
    (tmp_path / "student-value").rename(tmp_path / "old-student-value")
    resumed = sample_round(student, teachers, seeds, tmp_path, 2, engine_factory=engine)
    assert launched == 3
    assert resumed["run"]["resumed"] == 2
    assert resumed["student_value"]["written"] == 1
    assert resumed["run"]["failed"] == summary["run"]["failed"]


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
    step["log_probs"] = [-70.0] * n
    alternative = prepare_replay(student.vocabulary, [[step]])
    logits = torch.zeros_like(prepared.reference)
    a = terms(logits, prepared)[0]
    b = terms(logits, alternative)[0]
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
    monkeypatch.setattr(module, "AlphaEngine", lambda **kwargs: Journey())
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
        rounds=1,
    )
    module.run(args)
    held_path = tmp_path / "output/held-kd/summary.json"
    held_before = held_path.read_bytes()
    args.rounds = 2
    args.greedy_teacher_from_round = 2
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps(dict(muon=0.001, backbone=1e-5, embedding=0.001, head=3e-5)))
    args.learning_rates = str(rates)
    result = module.run(args)
    assert result["automatic_rl"] is False
    assert held_before == held_path.read_bytes()
    second = tmp_path / "output/round-0002"
    assert json.loads((second / "summary.json").read_text())["identity"]["greedy_teacher"]
    shards = RunShards(second / "run")
    runs = list(shards.runs([name for window in shards.window_names() for name in window]))
    assert {run["behavior"] for run in runs} == {"source", "student"}
    for run in runs:
        greedy = run["behavior"] == "source"
        assert (run["sampling"] == "argmax") == greedy
        for macro in run["macros"]:
            if greedy:
                assert macro["old_log_prob"] == 0
            for step in macro["steps"]:
                if step["forced"]:
                    continue
                labels = step["teacher_log_probs"]
                assert ("log_probs" not in step) == greedy
                if greedy:
                    candidates = step["frame"]["legal"]["candidates"]
                    assert candidates[labels.index(max(labels))]["candidate_ref"] == step["candidate_ref"]
    args.greedy_teacher_from_round = None
    restored, manifest = Learner.load(tmp_path / "policies/round-0002", "cpu")
    assert restored.updates > json.loads(
        (tmp_path / "policies/round-0001/manifest.json").read_bytes()
    )["progress"]["updates"]
    assert restored.config.head_lr == 3e-5
    assert restored.config.embedding_lr == 0.001
    latest = json.loads((tmp_path / "output/rounds.jsonl").read_text().splitlines()[-1])
    assert latest["learning_rates"]["head_decay"] == 3e-5
    args.learning_rates = None
    assert restored.model.value_steps > 0
    assert manifest["progress"]["value_gate"]["student"] is True
    assert manifest["progress"]["value_gate"]["policy_digest"] == policy_digest(
        restored.model
    )
    before = policy_digest(restored.model)
    monkeypatch.setattr(
        module,
        "AlphaEngine",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected engine")),
    )
    module.run(args)
    again, _ = Learner.load(tmp_path / "policies/round-0002", "cpu")
    assert policy_digest(again.model) == before

    monkeypatch.setattr(module, "AlphaEngine", lambda **kwargs: Journey())
    evaluated = []

    def student_at_milestone(learner, values, teachers, output, number, seeds, workers):
        evaluated.append(number)
        rate = 0.25 if number == 14 else 0.125
        return {"passed": False}, dict(wins=int(rate * 8), attempted=8, completed=8,
                                       win_rate=rate), {}

    monkeypatch.setattr(module, "evaluate_student", student_at_milestone)
    args.rounds = 4
    args.target_win_rate = 0.25
    milestone = module.run(args)
    assert evaluated == [4, 14]
    assert milestone["rounds"] == 14 and milestone["state"]["student_win_gate"]["passed"]
    skipped = tmp_path / "policies/round-0013/manifest.json"
    assert json.loads(skipped.read_bytes())["progress"]["value_gate"] is None
    assert module.run(args) == milestone
    assert evaluated == [4, 14]


def test_teacher_microbatcher_preserves_request_candidate_order():
    from main.learn.teachers import FrozenTeacher
    import queue, threading
    from concurrent.futures import ThreadPoolExecutor

    source = FrozenTeacher.__new__(FrozenTeacher)
    source.timeout = 2
    source._profile = [0, 0, 0.0, 0.0, 0.0]
    source.batch_wait = 0.002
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
    assert source.profile()[:2] == (len(calls), 8)
    assert all(duration >= 0 for duration in source.profile()[2:])
