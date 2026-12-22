"""Transparent demonstration rules (pure functions, unit-tested).

A rule *raises* one alert after ``raise_n`` consecutive readings meet its
condition and *clears* after ``clear_n`` consecutive readings that do not. While
active it never raises again. A missing measurement (None) changes nothing — it is
never treated as zero. Thresholds are illustrative software settings that require
local agronomic validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import RuleSettings


@dataclass(frozen=True)
class RuleDef:
    rule: str
    title: str
    metric: str
    comparator: str  # ">=" or "<="
    threshold: float
    unit: str
    raise_n: int
    clear_n: int

    def meets(self, value: float) -> bool:
        return value >= self.threshold if self.comparator == ">=" else value <= self.threshold

    def describe(self) -> str:
        word = "at or above" if self.comparator == ">=" else "at or below"
        return f"{self.raise_n} consecutive readings {word} {self.threshold:g}{self.unit}"


@dataclass
class RuleRuntime:
    count_trigger: int = 0
    count_clear: int = 0
    active: bool = False
    recent: list[dict] = field(default_factory=list)  # [{reading_id, ts, value}] of the current run


def rule_defs(s: RuleSettings) -> list[RuleDef]:
    return [
        RuleDef("high_humidity", "High humidity", "humidity_pct", ">=", s.humidity_high_pct, "%",
                s.consecutive_to_raise, s.consecutive_to_clear),
        RuleDef("low_soil_moisture", "Low soil moisture", "soil_moisture_pct", "<=", s.soil_low_pct, "%",
                s.consecutive_to_raise, s.consecutive_to_clear),
    ]


def step(rule: RuleDef, rt: RuleRuntime, value: float | None, reading_id: int, ts: str) -> tuple[RuleRuntime, str | None]:
    """Advance one rule by one reading. Returns (new state, 'raise' | 'clear' | None)."""
    if value is None:
        return rt, None
    new = RuleRuntime(rt.count_trigger, rt.count_clear, rt.active, list(rt.recent))
    if rule.meets(value):
        new.count_trigger += 1
        new.count_clear = 0
        new.recent = (new.recent + [{"reading_id": reading_id, "ts": ts, "value": value}])[-rule.raise_n:]
        if not new.active and new.count_trigger >= rule.raise_n:
            new.active = True
            return new, "raise"
        return new, None
    new.count_trigger = 0
    new.recent = []
    if new.active:
        new.count_clear += 1
        if new.count_clear >= rule.clear_n:
            new.active = False
            new.count_clear = 0
            return new, "clear"
    return new, None
