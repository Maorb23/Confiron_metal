from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Generation:
    output_tokens: int = 256
    reasoning_tokens: int | None = None
    thinking: str = "default"
    eos: str = "stop"
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    stop: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "stop", tuple(self.stop))
        if self.output_tokens < 1 or self.thinking not in {"default", "on", "off"}:
            raise ValueError("Invalid output budget/thinking mode")
        if self.eos not in {"stop", "ignore"}:
            raise ValueError("EOS must be stop or ignore")
        if self.reasoning_tokens is not None and self.reasoning_tokens < 1:
            raise ValueError("Reasoning budget must be positive")
        if not math.isfinite(self.temperature) or self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid sampling settings")
        if any(not isinstance(s, str) or not s for s in self.stop):
            raise ValueError("Stop sequences must be nonempty strings")


@dataclass(frozen=True)
class Completion:
    example_id: str
    text: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    output_tokens: int | None = None
    latency_s: float = 0.0
    ttft_s: float | None = None
    generation_error: str | None = None

    @property
    def truncated(self):
        return self.finish_reason in {"length", "max_tokens"}
