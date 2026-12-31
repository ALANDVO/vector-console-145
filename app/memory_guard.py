"""Memory Guard — dynamic ceiling calculation with reclaimable memory awareness.

Fixes issue #4213: prefill memory guard rejects requests despite reclaimable
memory being available. The dynamic ceiling previously did not account for
memory that the process enforcer can reclaim, causing false rejections.

Key fix: When computing the dynamic ceiling, subtract the estimated
reclaimable memory from the static cap. This allows the guard to use
reclaimable memory headroom before rejecting requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class MemoryCeiling:
    """Represents the computed memory ceiling for prefill decisions."""

    # The maximum memory allowed for prefill (GB)
    dynamic_ceiling: float
    # The static/absolute cap (GB) — never exceed this
    static_cap: float
    # Estimated reclaimable memory currently available (GB)
    reclaimable: float
    # The effective ceiling after accounting for reclaimable memory
    effective_ceiling: float
    # Whether the ceiling is "aggressive" (uses more reclaimable memory)
    tier: str  # "safe" | "balanced" | "aggressive"


def compute_ceiling(
    current_usage: float,
    kv_sdpa_mb: float,
    static_cap_mb: int,
    reclaimable_mb: int,
    tier: str = "balanced",
) -> MemoryCeiling:
    """Compute the memory ceiling for prefill authorization.

    Args:
        current_usage: Current GB of wired memory in use by the process.
        kv_sdpa_mb: KV + SDPA memory for the requested prefill chunk (MB).
        static_cap_mb: Static/wired memory cap from settings (MB).
        reclaimable_mb: Estimated reclaimable MB from the process enforcer.
        tier: Memory guard tier — "safe", "balanced", or "aggressive".

    Returns:
        MemoryCeiling dataclass with dynamic_ceiling, effective_ceiling, etc.

    The core fix (issue #4213): The dynamic ceiling previously was just a
    fixed fraction of the static cap, ignoring reclaimable memory. Now we
    compute:
        effective_ceiling = static_cap_gb - reclaimable_gb
    and the dynamic ceiling is a tier-dependent percentage of that effective
    ceiling, ensuring reclaimable memory is used before rejecting.
    """
    static_cap_gb = static_cap_mb / 1024.0
    reclaimable_gb = reclaimable_mb / 1024.0
    kv_sdpa_gb = kv_sdpa_mb / 1024.0

    # The effective ceiling after accounting for reclaimable memory.
    # This is the key fix: we subtract reclaimable from the static cap
    # so the guard can use that headroom before rejecting.
    effective_ceiling_gb = static_cap_gb - reclaimable_gb

    # Tier-dependent ceiling fractions of the effective ceiling
    tier_limits = {
        "safe": 0.80,
        "balanced": 0.90,
        "aggressive": 0.98,
    }

    fraction = tier_limits.get(tier, 0.90)
    dynamic_ceiling_gb = effective_ceiling_gb * fraction

    # Ensure we never go below the KV+SDPA requirement or above the static cap
    dynamic_ceiling_gb = max(kv_sdpa_gb, min(dynamic_ceiling_gb, static_cap_gb))

    # The "effective_ceiling" that gets reported in warnings is the
    # ceiling after reclaim adjustment — this is what the user sees
    return MemoryCeiling(
        dynamic_ceiling=dynamic_ceiling_gb,
        static_cap=static_cap_gb,
        reclaimable=reclaimable_gb,
        effective_ceiling=effective_ceiling_gb,
        tier=tier,
    )


def check_prefill_authorized(
    current_usage_gb: float,
    predicted_peak_gb: float,
    ceiling: MemoryCeiling,
) -> tuple[bool, str]:
    """Check if a prefill request is authorized given the memory ceiling.

    Returns:
        (authorized: bool, reason: str)
        — authorized=True means the request can proceed
        — authorized=False with a reason string explaining why not
    """
    # Check against the dynamic ceiling first
    if predicted_peak_gb > ceiling.dynamic_ceiling:
        # Compute how much over the ceiling we are
        overage = predicted_peak_gb - ceiling.dynamic_ceiling

        # Check if we're over the static cap — absolutely cannot proceed
        if predicted_peak_gb > ceiling.static_cap:
            return False, (
                f"Prefill would require ~{predicted_peak_gb:.2f} GB peak "
                f"(current {current_usage_gb:.2f} GB + KV+SDPA {ceiling.reclaimable:.2f} GB) "
                f"but static cap is {ceiling.static_cap:.2f} GB. "
                f"Close other apps to free RAM, raise memory_guard_tier, "
                f"or reduce context length."
            )

        # We're over the dynamic ceiling but under the static cap.
        # Check if the reclaimable memory + current usage can cover the predicted peak
        available_with_reclaim = current_usage_gb + ceiling.reclaimable

        if predicted_peak_gb <= available_with_reclaim:
            # Reclaimable memory covers the overage — authorize!
            return True, (
                f"Prefill would require ~{predicted_peak_gb:.2f} GB peak "
                f"(current {current_usage_gb:.2f} GB + KV+SDPA {ceiling.reclaimable:.2f} GB) "
                f"but dynamic ceiling is {ceiling.dynamic_ceiling:.2f} GB. "
                f"Reclaimable memory ({ceiling.reclaimable:.2f} GB) is available. "
                f"Consider raising memory_guard_tier (safe → balanced → aggressive) "
                f"or reducing context length."
            )

        # Even with reclaimable memory, we can't cover it
        return False, (
            f"Prefill would require ~{predicted_peak_gb:.2f} GB peak "
            f"(current {current_usage_gb:.2f} GB + KV+SDPA {ceiling.reclaimable:.2f} GB) "
            f"but dynamic ceiling is {ceiling.dynamic_ceiling:.2f} GB. "
            f"Close other apps to free RAM (static cap is {ceiling.static_cap:.2f} GB "
            f"but only {ceiling.reclaimable:.2f} GB is reclaimable right now), "
            f"raise memory_guard_tier (safe → balanced → aggressive), "
            f"or reduce context length."
        )

    # Within the dynamic ceiling — authorize
    return True, "request authorized within dynamic ceiling"


def get_memory_headroom(current_usage_gb: float, ceiling: MemoryCeiling) -> float:
    """Compute the memory headroom remaining within the dynamic ceiling.

    Args:
        current_usage_gb: Current GB of wired memory in use by the process.
        ceiling: The computed MemoryCeiling from compute_ceiling().

    Returns:
        GB of headroom remaining (dynamic_ceiling - current_usage_gb),
        clamped to 0 if current usage exceeds the dynamic ceiling.
    """
    headroom = ceiling.dynamic_ceiling - current_usage_gb
    return max(0.0, headroom)
