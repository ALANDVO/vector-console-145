"""Tests for the Memory Guard dynamic ceiling fix (issue #4213)."""

from app.memory_guard import (
    compute_ceiling,
    check_prefill_authorized,
    MemoryCeiling,
)


class TestComputeCeiling:
    """Test the compute_ceiling function."""

    def test_balanced_tier_with_reclaimable(self):
        """Balanced tier should account for reclaimable memory."""
        # 33.73 GB = 33.73 * 1024 = 34539.52 MB ≈ 34540 MB
        # Use exact values: static_cap_mb=122880 → 120 GB, reclaimable_mb=34540 → ~33.73 GB
        ceiling = compute_ceiling(
            current_usage=74.73,
            kv_sdpa_mb=3320,  # 3.32 GB
            static_cap_mb=122880,  # 120 GB = 122880 MB
            reclaimable_mb=34540,  # ≈33.73 GB (34540/1024=33.73046875)
            tier="balanced",
        )
        # effective_ceiling = 120 - 33.7305 ≈ 86.2695
        assert abs(ceiling.effective_ceiling - 86.27) < 0.15, (
            f"effective_ceiling should be ~86.27, got {ceiling.effective_ceiling}"
        )
        # dynamic_ceiling = effective * 0.90 ≈ 77.6425
        assert abs(ceiling.dynamic_ceiling - 77.64) < 0.15, (
            f"dynamic_ceiling should be ~77.64, got {ceiling.dynamic_ceiling}"
        )
        # reclaimable in GB
        assert abs(ceiling.reclaimable - 33.73) < 0.15, (
            f"reclaimable should be ~33.73, got {ceiling.reclaimable}"
        )
        assert abs(ceiling.static_cap - 120.0) < 0.1, (
            f"static_cap should be ~120.0, got {ceiling.static_cap}"
        )
        assert ceiling.tier == "balanced"

    def test_aggressive_tier_uses_more_reclaim(self):
        """Aggressive tier should have higher fraction of effective ceiling."""
        ceil_balanced = compute_ceiling(
            current_usage=74.73,
            kv_sdpa_mb=3320,
            static_cap_mb=122880,
            reclaimable_mb=34540,
            tier="balanced",
        )
        ceil_aggressive = compute_ceiling(
            current_usage=74.73,
            kv_sdpa_mb=3320,
            static_cap_mb=122880,
            reclaimable_mb=34540,
            tier="aggressive",
        )
        # aggressive: 98% of effective; balanced: 90% of effective
        assert ceil_aggressive.dynamic_ceiling > ceil_balanced.dynamic_ceiling, (
            "Aggressive tier should have higher dynamic ceiling than balanced"
        )

    def test_no_reclaimable_memory(self):
        """With 0 reclaimable, effective ceiling = static cap."""
        ceiling = compute_ceiling(
            current_usage=74.73,
            kv_sdpa_mb=3320,
            static_cap_mb=122880,  # 120 GB
            reclaimable_mb=0,
            tier="balanced",
        )
        # effective_ceiling = 120 - 0 = 120 GB
        assert abs(ceiling.effective_ceiling - 120.0) < 0.1, (
            f"effective_ceiling should be ~120.0, got {ceiling.effective_ceiling}"
        )
        assert abs(ceiling.dynamic_ceiling - 108.0) < 0.1, (
            f"dynamic_ceiling should be ~108.0 (90% of 120), got {ceiling.dynamic_ceiling}"
        )


class TestCheckPrefillAuthorized:
    """Test the check_prefill_authorized function."""

    def test_authorized_within_dynamic_ceiling(self):
        """Request within dynamic ceiling should be authorized."""
        ceiling = MemoryCeiling(
            dynamic_ceiling=77.82,
            static_cap=120.0,
            reclaimable=33.73,
            effective_ceiling=86.27,
            tier="balanced",
        )
        authorized, reason = check_prefill_authorized(
            current_usage_gb=74.73,
            predicted_peak_gb=75.0,
            ceiling=ceiling,
        )
        assert authorized is True, f"Should be authorized: {reason}"

    def test_reclaimed_memory_covers_overage_issue_4213(self):
        """The core fix: request over dynamic ceiling but covered by reclaimable memory.

        This reproduces the exact scenario from issue #4213:
        - current: 74.73 GB
        - predicted peak: 78.05 GB
        - dynamic ceiling: 77.82 GB
        - reclaimable: 33.73 GB
        - static cap: 120 GB
        """
        ceiling = MemoryCeiling(
            dynamic_ceiling=77.82,
            static_cap=120.0,
            reclaimable=33.73,
            effective_ceiling=86.27,
            tier="balanced",
        )
        # predicted_peak = 78.05, current = 74.73, overage = 3.32 GB
        # reclaimable = 33.73 GB > 3.32 GB overage, so should be authorized
        authorized, reason = check_prefill_authorized(
            current_usage_gb=74.73,
            predicted_peak_gb=78.05,
            ceiling=ceiling,
        )
        assert authorized is True, (
            f"Request should be authorized when reclaimable memory covers overage. "
            f"Reason: {reason}"
        )

    def test_without_reclaim_still_rejected(self):
        """When no reclaimable memory, request over dynamic ceiling should be rejected."""
        ceiling = MemoryCeiling(
            dynamic_ceiling=55.0,
            static_cap=60.0,
            reclaimable=0.0,
            effective_ceiling=60.0,
            tier="balanced",
        )
        authorized, reason = check_prefill_authorized(
            current_usage_gb=58.0,
            predicted_peak_gb=59.0,
            ceiling=ceiling,
        )
        assert authorized is False, (
            "Request should be rejected when no reclaimable memory and over ceiling"
        )

    def test_exceeds_static_cap_always_rejected(self):
        """Request exceeding static cap should always be rejected regardless of reclaim."""
        ceiling = MemoryCeiling(
            dynamic_ceiling=100.0,
            static_cap=100.0,
            reclaimable=50.0,
            effective_ceiling=50.0,
            tier="aggressive",
        )
        authorized, reason = check_prefill_authorized(
            current_usage_gb=80.0,
            predicted_peak_gb=120.0,
            ceiling=ceiling,
        )
        assert authorized is False, (
            "Request exceeding static cap should always be rejected"
        )

    def test_check_prefill_authorized_vs_check_auth(self):
        """check_prefill_authorized should work correctly."""
        ceiling = MemoryCeiling(
            dynamic_ceiling=77.82,
            static_cap=120.0,
            reclaimable=33.73,
            effective_ceiling=86.27,
            tier="balanced",
        )
        auth_auth, auth_reason = check_prefill_authorized(
            current_usage_gb=74.73,
            predicted_peak_gb=78.05,
            ceiling=ceiling,
        )
        # The core fix: should be authorized when reclaimable covers the overage
        assert auth_auth is True
