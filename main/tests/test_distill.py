"""Distillation (`main.distill`): a round's decisions each drawn from its own source network."""

from main.distill import WAVE, DistillSamplers, sample_round
from main.env.protocol import CHARACTERS
from main.play.rollout import RolloutRunner
from main.tests.journeys import TEMPERATURES, Journey, learner


def test_a_distillation_round_draws_each_decision_from_its_own_source(tmp_path):
    fights, outside = learner(seed=0), learner(seed=1)
    runner = RolloutRunner(fights.model, fights.vocabulary, precision="no", ascension=0, temperatures=TEMPERATURES)
    seeds = {character: [f"{character}-seed"] for character in CHARACTERS[:2]}
    with DistillSamplers(lambda: Journey(4, 2), fights.model, outside.model, fights.vocabulary,
                         inside=TEMPERATURES["combat"], engines=2, processes=1) as pool:
        summary = sample_round(pool, runner, seeds, tmp_path / "round")
    # The fights' decisions by the fights' network, the rest by the outside's.
    assert summary["rows"]["fights"] > 0 and summary["rows"]["outside"] > 0
    assert summary[WAVE]["written"] == 2 and summary[WAVE]["distributions"]
