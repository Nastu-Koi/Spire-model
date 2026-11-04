"""Isolated, serial engine workers with pinned dependencies and bounded I/O."""

import hashlib
import json
import os
import sys
from pathlib import Path

from main.env.engine import CliEngine
from main.env.protocol import ProtocolError

ROOT = Path(__file__).resolve().parents[1]
# Pinned solver copy and the machine-local configuration; never committed.
SOLVER_DIR = ROOT / "combat_solver_cli/lib"
DEFAULT_CONFIG = SOLVER_DIR / "config.json"


class InfrastructureError(RuntimeError):
    """Stop the search and retain the frontier; this is not a bad game branch."""


def configuration(path=DEFAULT_CONFIG):
    try:
        config = json.loads(Path(path).read_text())
        for key in ("solver_dll", "game_dll"):
            if (
                hashlib.sha256(Path(config[key]).read_bytes()).hexdigest()
                != config[key + "_sha256"]
            ):
                raise InfrastructureError(
                    f"{key} changed; configure and validate again"
                )
        if not Path(config["worker_dll"]).is_file():
            raise InfrastructureError("Build the worker first")
        return config
    except (OSError, ValueError, KeyError) as exc:
        raise InfrastructureError(f"Invalid worker configuration: {exc}") from exc


# The solver's search allocates quickly. The runtime's default young generation is a
# few megabytes, collected in step with a background collector, which interrupts the
# search every few milliseconds of work; with a larger one a search cut off by its
# time budget expands about a quarter more nodes. The caller's environment overrides.
RUNTIME = {"DOTNET_gcConcurrent": "0", "DOTNET_GCgen0size": hex(128 << 20)}


def environment(config):
    return {
        **RUNTIME,
        **os.environ,
        "STS2_LIB": str(Path(config["game_dll"]).parent),
        "COMBAT_SOLVER_DLL": config["solver_dll"],
        "COMBAT_SOLVER_DEPENDENCIES": os.pathsep.join(config["dependency_dirs"]),
    }


class SolverEngine(CliEngine):
    def __init__(self, config=DEFAULT_CONFIG, timeout=150):
        config = Path(config).resolve()
        configuration(config)
        launcher = ROOT / "combat_solver_cli/launch.py"
        if not launcher.is_file():
            raise InfrastructureError(f"Worker launcher disappeared: {launcher}")
        try:
            # The replay fixtures were recorded with every act's first version.
            super().__init__(
                [sys.executable, str(launcher), str(config)],
                root=ROOT / "sts2-cli",
                timeout=timeout,
                act_selection=None,
            )
        except (OSError, ProtocolError, TimeoutError) as exc:
            raise InfrastructureError(f"Worker could not start: {exc}") from exc

    def send(self, command):
        try:
            return super().send(command)
        except (OSError, ProtocolError, TimeoutError) as exc:
            raise InfrastructureError(f"Worker transport failed: {exc}") from exc

    def solver(
        self,
        command,
        frame,
        *,
        budget_ms=1000,
        potions=False,
        potion_policy=None,
        potion_directives=None,
        potion_costs=None,
        final_boss_potion_costs=None,
        potion_reserve=None,
        reuse_turn_plan=False,
        reuse_route=False,
        reuse_within_budget=False,
        beam_width=60,
        beam_portfolio=True,
        boss_budget_ms=None,
    ):
        routing = frame["routing"]
        return self.send(
            dict(
                cmd=command,
                budget_ms=budget_ms,
                potions=potions,
                reuse_turn_plan=reuse_turn_plan,
                beam_width=beam_width,
                beam_portfolio=beam_portfolio,
                **(
                    {"boss_budget_ms": boss_budget_ms}
                    if boss_budget_ms is not None
                    else {}
                ),
                **({"potion_policy": potion_policy} if potion_policy else {}),
                **({"potion_directives": potion_directives} if potion_directives else {}),
                **({"potion_costs": list(potion_costs)} if potion_costs else {}),
                **({"final_boss_potion_costs": list(final_boss_potion_costs)} if final_boss_potion_costs else {}),
                **({"potion_reserve": potion_reserve} if potion_reserve is not None else {}),
                **({"reuse_route": True} if reuse_route else {}),
                **({"reuse_within_budget": True} if reuse_within_budget else {}),
                **{
                    k: routing[k]
                    for k in ("decision_id", "state_version", "selection_revision")
                    if k in routing
                },
            )
        )

    def solve(self, frame, **options):
        return self.solver("solver_solve", frame, **options)

    def step(self, frame, **options):
        return self.solver("solver_step", frame, **options)
