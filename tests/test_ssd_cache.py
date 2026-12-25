"""Tests for SSD prompt caching with configurable stride (issue #2647)."""

from app.ssd_cache import (
    SSDPromptCache,
    SSDSnapshot,
    SSDCacheConfig,
    SSDCacheState,
    BLOCK_SIZE,
    create_default_cache,
    create_stride_cache,
)


class TestSSDCacheInitialization:
    """Test SSD cache initialization and basic properties."""

    def test_default_cache_stride_1(self):
        """Default cache has stride=1 (store every boundary)."""
        cache = create_default_cache()
        assert cache.config.stride == 1
        assert cache.config.enabled is True

    def test_stride_cache_stride_2(self):
        """Stride cache with stride=2."""
        cache = create_stride_cache(2)
        assert cache.config.stride == 2
        assert cache.config.enabled is True

    def test_disabled_cache(self):
        """Cache with enabled=False skips all snapshots."""
        config = SSDCacheConfig(enabled=False, stride=1)
        cache = SSDPromptCache(config=config)
        assert cache.config.enabled is False


class TestShouldStoreSnapshot:
    """Test the should_store_snapshot method."""

    def test_stride_1_stores_every_block(self):
        """stride=1 stores snapshots at every block index."""
        cache = create_default_cache()  # stride=1
        for i in range(10):
            assert cache.should_store_snapshot(i) is True, (
                f"stride=1 should store at block {i}"
            )

    def test_stride_2_stores_every_other(self):
        """stride=2 stores at blocks 0, 2, 4, ..."""
        cache = create_stride_cache(2)
        for i in range(10):
            expected = i % 2 == 0
            assert cache.should_store_snapshot(i) == expected, (
                f"stride=2 at block {i}: expected={expected}, got {cache.should_store_snapshot(i)}"
            )

    def test_stride_3_stores_third(self):
        """stride=3 stores at blocks 0, 3, 6, ..."""
        cache = create_stride_cache(3)
        for i in range(10):
            expected = i % 3 == 0
            assert cache.should_store_snapshot(i) == expected, (
                f"stride=3 at block {i}: expected={expected}, got {cache.should_store_snapshot(i)}"
            )

    def test_disabled_never_stores(self):
        """Cache disabled never stores snapshots."""
        config = SSDCacheConfig(enabled=False, stride=1)
        cache = SSDPromptCache(config=config)
        for i in range(10):
            assert cache.should_store_snapshot(i) is False


class TestStoreSnapshot:
    """Test storing snapshots with stride control."""

    def test_stride_1_stores_all(self):
        """stride=1 stores all snapshots."""
        cache = create_default_cache()
        snapshots = []
        for i in range(5):
            snap = cache.store_snapshot(i, total_tokens=(i + 1) * BLOCK_SIZE)
            assert snap is not None, f"Should store at block {i}"
            snapshots.append(snap)
        assert len(snapshots) == 5

    def test_stride_2_stores_half(self):
        """stride=2 stores only half the snapshots."""
        cache = create_stride_cache(2)
        snapshots = []
        for i in range(6):
            snap = cache.store_snapshot(i, total_tokens=BLOCK_SIZE)
            if snap is not None:
                snapshots.append(snap)
        # Blocks 0, 2, 4 should be stored (3 out of 6)
        assert len(snapshots) == 3
        assert snapshots[0].block_index == 0
        assert snapshots[1].block_index == 2
        assert snapshots[2].block_index == 4

    def test_stride_3_stores_third(self):
        """stride=3 stores 1/3 of snapshots."""
        cache = create_stride_cache(3)
        snapshots = []
        for i in range(9):
            snap = cache.store_snapshot(i, total_tokens=BLOCK_SIZE)
            if snap is not None:
                snapshots.append(snap)
        # Blocks 0, 3, 6 should be stored (3 out of 9)
        assert len(snapshots) == 3
        assert snapshots[0].block_index == 0
        assert snapshots[1].block_index == 3
        assert snapshots[2].block_index == 6

    def test_store_updates_state(self):
        """Storing a snapshot updates the cache state."""
        cache = create_default_cache()
        snap = cache.store_snapshot(0, total_tokens=BLOCK_SIZE)
        assert snap is not None
        stats = cache.get_coverage_stats()
        assert stats["snapshot_count"] == 1
        assert stats["write_reduction_factor"] == 1.0  # stride=1 = no reduction

    def test_store_reduces_with_higher_stride(self):
        """Higher stride should reduce write count."""
        cache = create_stride_cache(4)
        # Store at blocks 0, 1, 2, 3, 4, 5, 6, 7
        for i in range(8):
            cache.store_snapshot(i, total_tokens=BLOCK_SIZE)
        stats = cache.get_coverage_stats()
        # stride=4 should give ~4x reduction (only blocks 0, 4 stored)
        assert stats["write_reduction_factor"] <= 0.3  # at most 1/4


class TestRetrieveSnapshot:
    """Test retrieving stored snapshots."""

    def test_retrieve_stored_snapshot(self):
        """Can retrieve a snapshot that was stored."""
        cache = create_default_cache()
        cache.store_snapshot(0, total_tokens=BLOCK_SIZE)
        snap = cache.get_snapshot_at_block(0)
        assert snap is not None
        assert snap.block_index == 0
        assert snap.stride == 1

    def test_none_when_not_stored(self):
        """Returns None for block where stride skipped storage."""
        cache = create_stride_cache(2)
        # Block 1 should not have been stored with stride=2
        snap = cache.get_snapshot_at_block(1)
        assert snap is None

    def test_retrieve_middle_block(self):
        """Retrieve snapshot at a middle block index."""
        cache = create_stride_cache(3)
        cache.store_snapshot(3, total_tokens=BLOCK_SIZE * 2)
        snap = cache.get_snapshot_at_block(3)
        assert snap is not None
        assert snap.block_index == 3


class TestCoverageStats:
    """Test coverage statistics."""

    def test_stride_1_no_reduction(self):
        """stride=1 gives 1x (no reduction)."""
        cache = create_default_cache()
        for i in range(5):
            cache.store_snapshot(i, total_tokens=BLOCK_SIZE)
        stats = cache.get_coverage_stats()
        assert stats["stride"] == 1
        assert abs(stats["write_reduction_factor"] - 1.0) < 0.01

    def test_stride_4_reduction(self):
        """stride=4 should give ~4x write reduction."""
        cache = create_stride_cache(4)
        for i in range(20):
            cache.store_snapshot(i, total_tokens=BLOCK_SIZE)
        stats = cache.get_coverage_stats()
        assert stats["stride"] == 4
        # With stride=4, only 1/4 of blocks get snapshots
        assert 0.2 < stats["write_reduction_factor"] < 0.5


class TestEnableDisable:
    """Test enabling/disabling the cache."""

    def test_enabled_false_skips_all(self):
        """Cache disabled skips all snapshot storage."""
        config = SSDCacheConfig(enabled=False, stride=2)
        cache = SSDPromptCache(config=config)
        for i in range(10):
            assert cache.should_store_snapshot(i) is False
            cache.store_snapshot(i, total_tokens=BLOCK_SIZE)  # Should return None

    def test_toggling_stride(self):
        """Changing stride at runtime resets state."""
        cache = create_default_cache()
        # Store with stride=1
        cache.store_snapshot(0, BLOCK_SIZE)
        assert cache.get_coverage_stats()["snapshot_count"] >= 1

        # Change to stride=2
        cache.set_stride(2)
        stats = cache.get_coverage_stats()
        assert stats["stride"] == 2


class TestMultiBlock:
    """Test multi-block snapshot scenarios."""

    def test_should_store_snapshot_multi_stride1(self):
        """Multi-block range storage with stride=1."""
        cache = create_default_cache()  # stride=1
        # A range of 2 blocks starting at 0 should be stored
        assert cache.should_store_snapshot_multi(0, 2) is True
        # A range of 5 blocks starting at 1 with stride=2
        cache2 = create_stride_cache(2)
        # end_block = 1 + 5 - 1 = 5, 5 % 2 = 1, so False
        assert cache2.should_store_snapshot_multi(1, 5) is False

    def test_should_store_snapshot_multi_stride2_block0(self):
        """Multi-block starting at block 0 with stride=2."""
        cache = create_stride_cache(2)
        # A range of 1 block starting at block 0: end_block=0, 0%2==0 → True
        assert cache.should_store_snapshot_multi(0, 1) is True
        # A range of 2 blocks starting at block 0: end_block=1, 1%2==1 → False
        assert cache.should_store_snapshot_multi(0, 2) is False


class TestEnableDisable:
    """Test enabling/disabling the cache."""

    def test_enabled_false_skips_all(self):
        """Cache disabled skips all snapshot storage."""
        config = SSDCacheConfig(enabled=False, stride=2)
        cache = SSDPromptCache(config=config)
        for i in range(10):
            assert cache.should_store_snapshot(i) is False
            cache.store_snapshot(i, total_tokens=BLOCK_SIZE)  # Should return None

    def test_toggling_stride(self):
        """Changing stride at runtime resets state."""
        cache = create_default_cache()
        # Store with stride=1
        cache.store_snapshot(0, BLOCK_SIZE)
        assert cache.get_coverage_stats()["snapshot_count"] >= 1

        # Change to stride=2
        cache.set_stride(2)
        stats = cache.get_coverage_stats()
        assert stats["stride"] == 2
