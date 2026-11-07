"""Controller actions remain replay evidence, separate from policy samples."""


import pytest

from main.data.shards import samples as training_samples, validate_run
from main.env.protocol import ProtocolError
from main.play.testing import demonstration


@pytest.mark.parametrize("phase", ["crystal_sphere", "treasure"])
def test_cached_environment_macro_cannot_reenter_training(phase):
    run = demonstration("Ironclad", "fixture", 4, 2)
    macro = run["macros"][0]
    macro["phase"] = phase
    for step in macro["steps"]:
        step["frame"]["public"]["phase"] = phase
    assert validate_run(run) is run  # The historical evidence stays readable.
    assert len(training_samples([run])) == len(run["macros"]) - 1
    assert all(item.phase != phase for item in training_samples([run]))
    macro["phase"] = "combat"
    with pytest.raises(ProtocolError, match="phase disagrees"):
        validate_run(run)
