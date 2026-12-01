from pathlib import Path

from main.distill import prune_distill_round
from main.ppo import KEEP_RAW_ROUNDS, prune_round_artifacts


def test_ppo_prune_round_artifacts_keeps_practice_window_and_reports(tmp_path):
    for number in range(1, 6):
        rdir = tmp_path / f"round-{number:04d}"
        (rdir / "runs-000" / "accepted").mkdir(parents=True)
        (rdir / "runs-000" / "accepted" / "00000.jsonl.gz").write_bytes(b"raw")
        (rdir / "practice" / "accepted").mkdir(parents=True)
        (rdir / "practice" / "accepted" / "00000.jsonl.gz").write_bytes(b"prac")
        (rdir / "report.json").write_text('{"complete": true}')
        (rdir / "practice-starts.json").write_text('{"starts": []}')

    assert KEEP_RAW_ROUNDS == 3
    prune_round_artifacts(tmp_path, completed_round=5)

    # Rounds 1 and 2 are outside the 3-round window (3, 4, 5): raw shards pruned, reports kept.
    for number in (1, 2):
        rdir = tmp_path / f"round-{number:04d}"
        assert not (rdir / "runs-000").exists()
        assert not (rdir / "practice").exists()
        assert (rdir / "report.json").is_file()
        assert (rdir / "practice-starts.json").is_file()

    # Rounds 3, 4, 5 remain completely intact for practice planning and resume.
    for number in (3, 4, 5):
        rdir = tmp_path / f"round-{number:04d}"
        assert (rdir / "runs-000" / "accepted" / "00000.jsonl.gz").is_file()
        assert (rdir / "practice" / "accepted" / "00000.jsonl.gz").is_file()


def test_distill_prune_round_keeps_latest_round_and_held_kd(tmp_path):
    (tmp_path / "held-kd").mkdir()
    (tmp_path / "held-kd" / "index.jsonl.gz").write_bytes(b"held")
    for number in range(1, 4):
        rdir = tmp_path / f"round-{number:04d}"
        (rdir / "run" / "accepted").mkdir(parents=True)
        (rdir / "run" / "accepted" / "00000.jsonl.gz").write_bytes(b"raw")
        (rdir / "student-value").mkdir()
        (rdir / "summary.json").write_text("{}")
        (rdir / "sampling-identity.json").write_text("{}")

    prune_distill_round(tmp_path, completed_round=3)

    assert (tmp_path / "held-kd" / "index.jsonl.gz").is_file()
    for number in (1, 2):
        rdir = tmp_path / f"round-{number:04d}"
        assert not (rdir / "run").exists()
        assert not (rdir / "student-value").exists()
        assert (rdir / "summary.json").is_file()
        assert (rdir / "sampling-identity.json").is_file()
    assert (tmp_path / "round-0003" / "run" / "accepted" / "00000.jsonl.gz").is_file()
