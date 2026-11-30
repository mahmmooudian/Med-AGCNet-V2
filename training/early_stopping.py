
from __future__ import annotations

import math


class EarlyStopping:
    """
    Early stopping based on validation ROC-AUC.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "max",
    ) -> None:

        if patience < 1:
            raise ValueError("Invalid patience")

        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("Invalid min_delta")

        if mode not in ("max", "min"):
            raise ValueError("Invalid mode")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.reset()

    def reset(self) -> None:

        self.best_score = None
        self.best_epoch = None

        self.counter = 0
        self.should_stop = False

    def is_improvement(
        self,
        score: float,
    ) -> bool:

        if self.best_score is None:
            return True

        if self.mode == "max":

            return (
                score
                > self.best_score + self.min_delta
            )

        return (
            score
            < self.best_score - self.min_delta
        )

    def step(
        self,
        score: float,
        epoch: int,
    ) -> bool:

        if not math.isfinite(score):
            raise ValueError("Non-finite score")

        if epoch < 1:
            raise ValueError("Invalid epoch")

        if self.should_stop:
            return True

        if self.is_improvement(score):

            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.counter = 0

        else:

            self.counter += 1

            if self.counter >= self.patience:

                self.should_stop = True

        return self.should_stop

    def state_dict(self) -> dict:

        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(
        self,
        state: dict,
    ) -> None:

        if (
            state["patience"] != self.patience
            or state["min_delta"] != self.min_delta
            or state["mode"] != self.mode
        ):

            raise ValueError(
                "Early stopping configuration mismatch"
            )

        self.best_score = state["best_score"]
        self.best_epoch = state["best_epoch"]
        self.counter = state["counter"]
        self.should_stop = state["should_stop"]
