"""Pure rule engine: consecutive-reading alerts, no repeats, recovery, missing values."""
from __future__ import annotations

from croppulse_api.config import RuleSettings
from croppulse_api.rules import RuleRuntime, rule_defs, step

HUM = rule_defs(RuleSettings())[0]
SOIL = rule_defs(RuleSettings())[1]


def run(rule, values):
    rt, events = RuleRuntime(), []
    for i, v in enumerate(values):
        rt, ev = step(rule, rt, v, i, f"t{i}")
        events.append(ev)
    return rt, events


def test_no_alert_after_two_high_readings():
    rt, ev = run(HUM, [88, 90])
    assert ev == [None, None] and not rt.active and rt.count_trigger == 2


def test_exactly_one_alert_on_third_and_no_repeats_while_active():
    rt, ev = run(HUM, [88, 90, 91, 92, 93, 95])
    assert ev == [None, None, "raise", None, None, None]
    assert rt.active and [r["value"] for r in rt.recent] == [92, 93, 95]


def test_single_outlier_does_not_alert():
    _, ev = run(HUM, [65, 95, 64, 66, 96, 65])
    assert "raise" not in ev


def test_recovery_after_three_normal_readings_and_interruption_resets():
    _, ev = run(HUM, [90, 90, 90, 70, 70, 90, 70, 70, 70])
    assert ev.count("raise") == 1
    assert ev.index("clear") == 8  # the 90 at index 5 interrupted the clearing run


def test_missing_measurement_is_never_zero():
    rt, ev = run(SOIL, [20, None, 20, None, 20])
    assert ev[4] == "raise" and rt.count_trigger == 3
    rt2, ev2 = run(SOIL, [None, None, None])
    assert not rt2.active and rt2.count_trigger == 0 and ev2 == [None, None, None]


def test_threshold_boundary_inclusive():
    assert HUM.meets(85.0) and not HUM.meets(84.99)
    assert SOIL.meets(25.0) and not SOIL.meets(25.01)
