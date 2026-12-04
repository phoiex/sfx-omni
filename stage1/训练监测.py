"""Runtime checks and checkpoint decisions for the 1,500-example pure-LoRA experiment."""

from dataclasses import dataclass, asdict
from math import cos, isclose, isfinite, pi


def learning_rate(step, steps_per_epoch):
    """Return the rate used for this update, including after an exact resume."""
    end = 2 * steps_per_epoch
    if not 1 <= step <= end or end < 2:
        raise ValueError("Update cursor falls outside the signed two-epoch schedule")
    return 3e-6 + (3e-5 - 3e-6) * (1 + cos(pi * (step - 1) / (end - 1))) / 2


def checkpoints(steps_per_epoch):
    first = {0, 2, 8, 16, 32, (steps_per_epoch + 1) // 2, steps_per_epoch}
    return sorted(n for n in first if n <= steps_per_epoch) + [
        steps_per_epoch + (steps_per_epoch + 1) // 2,
        2 * steps_per_epoch,
    ]


def inspect_update(*, row, by_id, expected_units, expected_lr, frozen_equal, bridge_calls):
    """Consume the measured production ledger. by_id assigns each exposure one reporting stratum."""
    if not frozen_equal or bridge_calls != 0:
        raise ValueError("Frozen logits / frame identity changed or language bridge was called")
    if row["denominator"] != expected_units or expected_units <= 0:
        raise ValueError("Effective teacher denominator differs from the registered batch")
    groups = {"lora_00_09", "lora_10_23"}
    if any(set(row[k]) != groups for k in ("group_rates", "group_step_l2", "grad_group_preclip_l2")):
        raise ValueError("Unexpected LoRA groups")
    if any(
        not isclose(x, expected_lr, rel_tol=1e-7, abs_tol=1e-12) for x in row["group_rates"].values()
    ):
        raise ValueError("Actual optimizer rates differ from the current schedule")
    scalars = [
        row["grad_preclip_l2"],
        row["clip_scale"],
        row["ce_sum"],
        row["normalized_ce"],
        *row["grad_group_preclip_l2"].values(),
        *row["group_step_l2"].values(),
    ]
    if (
        not all(isfinite(v) for v in scalars)
        or row["grad_preclip_l2"] <= 0
        or max(row["group_step_l2"].values()) <= 0
    ):
        raise ValueError("Nonfinite values, zero effective gradient, or zero measured update")
    if not 0 < row["clip_scale"] <= 1 or any(x < 0 for x in row["group_step_l2"].values()):
        raise ValueError("Invalid measured gradient clipping or parameter movement")
    strata = {}
    for sample in row["witnesses"]:
        key = by_id[sample["id"]]
        units, numerator = sample["ce_units"], sample["ce_sum"]
        if type(units) is not int or units < 0 or not isfinite(numerator) or numerator < 0:
            raise ValueError("Invalid per-exposure CE count/loss")
        current = strata.setdefault(key, {"numerator": 0.0, "units": 0, "exposures": 0})
        current["numerator"] += numerator
        current["units"] += units
        current["exposures"] += 1
    total = sum(x["numerator"] for x in strata.values())
    if sum(x["units"] for x in strata.values()) != expected_units or not isclose(
        total, row["ce_sum"], rel_tol=1e-6, abs_tol=1e-5
    ):
        raise ValueError("Token loss or denominator does not reconcile to the batch")
    if not isclose(total / expected_units, row["normalized_ce"], rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("Normalized CE does not match the actual numerator/denominator")
    for v in strata.values():
        v["ce_per_token"] = v["numerator"] / v["units"] if v["units"] else None
    return {
        "update": row["update"],
        "ce_sum": total,
        "ce_tokens": expected_units,
        "loss_ce": total / expected_units,
        "strata": strata,
        "grad_norm_pre_clip": row["grad_preclip_l2"],
        "clip_scale": row["clip_scale"],
        "group_rates": row["group_rates"],
        "group_step_l2": row["group_step_l2"],
    }


@dataclass(frozen=True)
class Monitor:
    static_quiet: int
    strict_change: int
    strict_pair: int
    false_quiet_on_motion: int
    complete_relation: int
    visible_details: int
    clear_false_refusal: int

    def validate(self):
        limits = [12, 12, 12, 12, 32, 46, 32]
        if any(
            type(x) is not int or not 0 <= x <= hi
            for x, hi in zip(asdict(self).values(), limits, strict=True)
        ):
            raise ValueError("Monitor count has a different denominator")
        if self.strict_pair > min(self.static_quiet, self.strict_change):
            raise ValueError("Paired hits exceed the static or dynamic numerator")


def flags(base, now):
    return {
        label
        for label, fails in {
            "static_quiet": now.static_quiet < 10,
            "dynamic_or_pair": max(
                base.strict_pair - now.strict_pair, base.strict_change - now.strict_change
            )
            >= 3,
            "real_relation": base.complete_relation - now.complete_relation >= 3,
            "visible_detail": base.visible_details - now.visible_details >= 4,
            "clear_false_refusal": now.clear_false_refusal > 2,
        }.items()
        if fails
    }


def semantic_gate(base, now, previous=None):
    """Call only on blinded semantic marks with the same locked denominators, after reconciliation."""
    for s in (base, now, previous):
        if s is not None:
            s.validate()
    current = flags(base, now)
    severe = now.static_quiet <= 6 or (
        now.false_quiet_on_motion >= 10
        and now.false_quiet_on_motion > base.false_quiet_on_motion
        and now.strict_change <= 2
    )
    repeated = current & flags(base, previous) if previous is not None else set()
    outcome = "stop" if severe or repeated else "warning" if current else "continue"
    return {
        "action": outcome,
        "severe_collapse": severe,
        "current_flags": sorted(current),
        "repeated_flags": sorted(repeated),
    }
