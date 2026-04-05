from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class EarlyStopping:
    patience: int
    best_score: float | None = None
    counter: int = 0
    should_stop: bool = False

    def step(self, score: float) -> bool:
        if self.best_score is None or score < self.best_score:
            self.best_score = score
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False
