"""Print installed Meridian signatures used to maintain the integration boundary."""

from __future__ import annotations

import inspect
import os

os.environ["MERIDIAN_BACKEND"] = "jax"

from meridian.analysis import optimizer
from meridian.data import input_data, load
from meridian.model import model

print(inspect.signature(input_data.InputData))
print(inspect.signature(load.CoordToColumns))
print(inspect.signature(load.CsvDataLoader))
print(inspect.signature(model.Meridian))
print(inspect.signature(model.Meridian.sample_prior))
print(inspect.signature(model.Meridian.sample_posterior))
print(inspect.signature(optimizer.BudgetOptimizer))
print(inspect.signature(optimizer.BudgetOptimizer.optimize))
print(inspect.signature(optimizer.OptimizationResults))
print(sorted(optimizer.OptimizationResults.__annotations__))
