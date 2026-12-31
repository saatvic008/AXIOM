"""Trained policy inference in plain NumPy.

A policy file is an ``.npz`` archive with the actor's weights and JSON metadata.
Loading never unpickles anything, so an untrusted file cannot execute code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from axiom.rl.spaces import ACTION_DIMS, OBSERVATION_FIELDS, OBSERVATION_SIZE

FORMAT_VERSION = 1


class PolicyFormatError(ValueError):
    """The file is not a policy compatible with this version of the spaces."""


class NumpyPolicy:
    """A tanh multilayer perceptron with one categorical head per action part."""

    def __init__(
        self,
        weights: list[NDArray[np.float32]],
        biases: list[NDArray[np.float32]],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not weights or len(weights) != len(biases):
            raise PolicyFormatError("a policy needs matching weight and bias layers")
        expected = OBSERVATION_SIZE
        for weight, bias in zip(weights, biases, strict=True):
            if weight.ndim != 2 or weight.shape[1] != expected or bias.shape != weight.shape[:1]:
                raise PolicyFormatError("layer shapes do not match")
            if not (np.isfinite(weight).all() and np.isfinite(bias).all()):
                raise PolicyFormatError("weights must be finite")
            expected = weight.shape[0]
        if expected != sum(ACTION_DIMS):
            raise PolicyFormatError("output size does not match the action space")
        self.weights = weights
        self.biases = biases
        self.metadata = metadata or {}

    def logits(self, observations: NDArray[np.float32]) -> NDArray[np.float32]:
        x = observations
        for weight, bias in zip(self.weights[:-1], self.biases[:-1], strict=True):
            x = np.tanh(x @ weight.T + bias)
        return x @ self.weights[-1].T + self.biases[-1]

    def act(self, observations: NDArray[np.float32]) -> NDArray[np.int64]:
        """Most likely action for each row: ``(trade_action, signal)``."""
        logits = self.logits(np.atleast_2d(observations))
        split = np.split(logits, np.cumsum(ACTION_DIMS)[:-1], axis=1)
        return np.stack([part.argmax(axis=1) for part in split], axis=1)

    def save(self, path: str | Path) -> None:
        header = {
            "format": FORMAT_VERSION,
            "layers": len(self.weights),
            "observation_fields": OBSERVATION_FIELDS,
            "action_dims": ACTION_DIMS,
            "metadata": self.metadata,
        }
        arrays: dict[str, Any] = {f"w{i}": w for i, w in enumerate(self.weights)}
        arrays |= {f"b{i}": b for i, b in enumerate(self.biases)}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, header=np.array(json.dumps(header)), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> NumpyPolicy:
        try:
            with np.load(path, allow_pickle=False) as data:
                header = json.loads(str(data["header"]))
                if header["format"] != FORMAT_VERSION:
                    raise PolicyFormatError("unsupported policy format")
                if tuple(header["observation_fields"]) != OBSERVATION_FIELDS:
                    raise PolicyFormatError("policy was trained on different observations")
                if tuple(header["action_dims"]) != ACTION_DIMS:
                    raise PolicyFormatError("policy was trained on different actions")
                weights = [data[f"w{i}"] for i in range(header["layers"])]
                biases = [data[f"b{i}"] for i in range(header["layers"])]
        except PolicyFormatError:
            raise
        except (OSError, KeyError, ValueError, TypeError, EOFError) as exc:
            raise PolicyFormatError(f"cannot read policy file: {path}") from exc
        return cls(weights, biases, header["metadata"])
