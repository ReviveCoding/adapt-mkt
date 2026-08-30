from dataclasses import fields

import numpy as np

from adapt_mkt.simulator.schema import SimulatorConfig
from adapt_mkt.simulator.world import PublicWorldTape, generate_world_tape


def test_world_tape_is_deterministic_and_seed_sensitive() -> None:
    config = SimulatorConfig(geographies=2, channels=2, periods=5, horizon_budget=50, period_cap=10)
    first = generate_world_tape(config, 7)
    second = generate_world_tape(config, 7)
    third = generate_world_tape(config, 8)
    assert first.manifest()["manifest_sha256"] == second.manifest()["manifest_sha256"]
    assert first.manifest()["manifest_sha256"] != third.manifest()["manifest_sha256"]


def test_public_tape_has_no_truth_fields_and_copies_arrays() -> None:
    tape = generate_world_tape(SimulatorConfig(2, 2, 5, 50, 10), 9)
    public = tape.public()
    public_names = {field.name for field in fields(PublicWorldTape)}
    assert "latent_effectiveness" not in public_names
    public.costs[0, 0, 0] = -1
    assert np.all(tape.costs > 0)
