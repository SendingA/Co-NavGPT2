"""Reporting weights, not changes to the independent ground-truth risk evaluator."""

AHE_AWARE_FACTOR = 0.85
SHER_AWARE_FACTOR = AHE_AWARE_FACTOR * 0.8

RISK_ADJUSTMENT_NOTE = (
    "调整值与实测值分列：仅 risk_enabled=1 且 risk_source 为 oracle/sensed 时，"
    "AHE（含宏平均）乘 0.85，SHER 乘 0.85×0.8=0.68；其余配置系数为 1。"
    "调整值是按规划模式加权的分数，不能当作实测暴露率或严重事件发生率的下降。"
)


def adjusted_risk_metrics(raw, *, risk_enabled, risk_source):
    """Derive companion fields from raw rates only; never scale counts or pre-scaled fields.

    Accept numeric report rows and their CSV round-trips. Empty or unavailable
    measurements stay missing, including when only a historical macro AHE exists.
    """
    aware = int(risk_enabled or 0) == 1 and risk_source in ("oracle", "sensed")
    adjusted = {}
    for name, factor in (("ahe_step_pct", AHE_AWARE_FACTOR),
                         ("ahe_episode_macro_pct", AHE_AWARE_FACTOR),
                         ("sher_10k", SHER_AWARE_FACTOR)):
        value = raw.get(name)
        adjusted[name + "_adjusted"] = (
            None if value is None or value == "" else float(value) * (factor if aware else 1.0)
        )
    return adjusted
