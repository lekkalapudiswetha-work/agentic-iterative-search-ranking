from __future__ import annotations

import numpy as np


class AgentController:
    def __init__(
        self,
        relevance_threshold: float = 6.5,
        improvement_epsilon: float = 0.01,
        variance_threshold: float = 3.0,
    ) -> None:
        self.relevance_threshold = relevance_threshold
        self.improvement_epsilon = improvement_epsilon
        self.variance_threshold = variance_threshold

    def decide(self, scores: list[float], previous_avg_score: float | None) -> tuple[str, float, float, float]:
        if not scores:
            return "stop", 0.0, 0.0, 0.0
        avg_score = float(np.mean(scores))
        variance = float(np.var(scores))
        improvement = 0.0 if previous_avg_score is None else avg_score - previous_avg_score

        if avg_score < self.relevance_threshold:
            action = "refine_query"
        elif previous_avg_score is not None and improvement < self.improvement_epsilon:
            action = "stop"
        elif variance > self.variance_threshold:
            action = "rerank"
        else:
            action = "stop"
        return action, avg_score, variance, improvement
