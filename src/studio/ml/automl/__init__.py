"""AutoML: choose and evaluate models. See ``run_experiment``."""

from studio.ml.automl.run import run_experiment
from studio.ml.automl.tabular import CandidateResult, Outcome

__all__ = ["CandidateResult", "Outcome", "run_experiment"]
