import itertools

import numpy as np
import pytest

from axiom.rl.policy import NumpyPolicy
from axiom.rl.spaces import ACTION_DIMS, OBSERVATION_SIZE


@pytest.fixture
def policy():
    """Small random policy, so tests do not depend on the trained artifact."""
    rng = np.random.default_rng(0)
    sizes = [OBSERVATION_SIZE, 8, sum(ACTION_DIMS)]
    pairs = list(itertools.pairwise(sizes))
    weights = [rng.normal(size=(b, a)).astype(np.float32) for a, b in pairs]
    biases = [np.zeros(b, dtype=np.float32) for _, b in pairs]
    return NumpyPolicy(weights, biases, {"note": "random"})
