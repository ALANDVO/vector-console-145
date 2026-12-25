"""SSD Prompt Caching with configurable stride.

Addresses issue #2647: Single-node SSD prompt caching stores full-prefix
snapshots per boundary (~850 MB each), inflating SSD usage.

The fix adds a configurable stride parameter: boundary snapshots are stored
only every Nth block boundary instead of every one. This reduces SSD write
volume by the stride factor at the cost of potentially re-prefilling up to
`stride * block_size` tokens on prefix reuse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


BLOCK_SIZE = 256  # Standard KV cache block size in tokens


@dataclass
class SSDSnapshot:
    """Represents a single SSD snapshot boundary entry."""
    block_index: int       # Zero-based block index where snapshot was taken
    block_count: int       # Number of blocks in this snapshot
    snapshot_tokens: int   # Total tokens represented (block_count * BLOCK_SIZE)
    stride: int            # Which stride this snapshot belongs to
    timestamp: float = field(default_factory=lambda: __import__("time").time())


@dataclass
class SSDCacheConfig:
    """Configuration for SSD prompt caching."""
    enabled: bool = True
    # Store a snapshot every Nth block boundary (stride=1 means every boundary)
    # stride=2 means every 2nd boundary, reducing writes by ~2x
    # stride=4 means every 4th boundary, reducing writes by ~4x
    stride: int = 1
    # Maximum number of snapshots to keep in the rotating window
    max_snapshots: int = 50
    # Window size in tokens for the rotating cache
    window_size: int = 1024
    # Whether to use incremental KV segments (from #2620) for sliceable KV
    use_incremental_segments: bool = True


@dataclass
class SSDCacheState:
    """Runtime state of the SSD cache."""
    config: SSDCacheConfig
    # Store: block_index -> SSDSnapshot
    snapshots: Dict[int, SSDSnapshot] = field(default_factory=dict)
    # Track: total tokens covered by all snapshots
    total_covered_tokens: int = 0
    # Write counter: total SSD write operations performed
    write_count: int = 0


class SSDPromptCache:
    """SSD-backed prompt cache with configurable stride.

    Stores boundary snapshots on SSD to avoid re-prefilling cached prefixes.
    With stride > 1, fewer snapshots are stored, reducing SSD write volume
    at the cost of potentially re-computing up to `stride * BLOCK_SIZE` tokens.
    """

    def __init__(self, config: SSDCacheConfig = None):
        self.config = config or SSDCacheConfig()
        self.state = SSDCacheState(config=self.config)

    def should_store_snapshot(self, block_index: int) -> bool:
        """Determine if a snapshot should be stored for the given block index.

        With stride=1 (default): store every boundary
        With stride=2: store every 2nd boundary (blocks 0, 2, 4, ...)
        With stride=N: store blocks 0, N, 2N, ...

        Args:
            block_index: The zero-based block index being processed

        Returns:
            True if a snapshot should be stored for this block
        """
        if not self.config.enabled:
            return False
        # stride=1: store every boundary
        # stride=2: store blocks 0, 2, 4, ...
        # stride=N: store blocks 0, N, 2N, ...
        return block_index % self.config.stride == 0

    def store_snapshot(self, block_index: int, total_tokens: int) -> Optional[SSDSnapshot]:
        """Store a boundary snapshot if stride permits.

        Args:
            block_index: The zero-based block index where the boundary occurs
            total_tokens: Total tokens represented by this snapshot

        Returns:
            The SSDSnapshot if stored, None if stride skipped storage
        """
        if not self.should_store_snapshot(block_index):
            return None

        snapshot = SSDSnapshot(
            block_index=block_index,  # Store the block index, not byte offset
            block_count=1,  # Single block boundary snapshot
            snapshot_tokens=total_tokens,
            stride=self.config.stride,
        )

        # Store in the rotating window, evicting oldest if over max
        self.state.snapshots[block_index] = snapshot
        self.state.total_covered_tokens += total_tokens
        self.state.write_count += 1

        # Enforce max_snapshots limit (simple eviction)
        if len(self.state.snapshots) > self.config.max_snapshots:
            # Remove the oldest entry
            oldest_key = min(self.state.snapshots.keys())
            removed = self.state.snapshots.pop(oldest_key)
            self.state.total_covered_tokens -= removed.snapshot_tokens

        return snapshot

    def should_store_snapshot_multi(
        self, block_index: int, block_count: int = 1
    ) -> bool:
        """Determine if a snapshot should be stored for a multi-block range.

        Used when a block range spans multiple boundaries.

        Args:
            block_index: Starting block index
            block_count: Number of blocks in the range

        Returns:
            True if a snapshot should be stored
        """
        if not self.config.enabled:
            return False
        # Check if the end block index would be stored
        end_block = block_index + block_count - 1
        return end_block % self.config.stride == 0

    def get_snapshot_at_block(self, block_index: int) -> Optional[SSDSnapshot]:
        """Retrieve a stored snapshot at the given block index.

        Args:
            block_index: The zero-based block index

        Returns:
            The SSDSnapshot if stored, None if not found (e.g., stride skipped it)
        """
        return self.state.snapshots.get(block_index)

    def get_coverage_stats(self) -> Dict:
        """Get statistics about cache coverage and write reduction.

        Returns:
            Dict with stride, write_reduction, snapshot_count, etc.
        """
        write_reduction = 1.0 / self.config.stride if self.config.stride > 0 else 1.0
        return {
            "stride": self.config.stride,
            "write_reduction_factor": write_reduction,
            "snapshot_count": len(self.state.snapshots),
            "total_covered_tokens": self.state.total_covered_tokens,
            "enabled": self.config.enabled,
        }

    def set_stride(self, stride: int) -> None:
        """Update the stride configuration at runtime.

        Args:
            stride: New stride value (1 = every boundary, 2 = every 2nd, etc.)
        """
        self.config.stride = max(1, stride)
        # Reset state when stride changes to avoid stale snapshot references
        self.state = SSDCacheState(config=self.config)


# Convenience function for quick setup
def create_default_cache() -> SSDPromptCache:
    """Create an SSDPromptCache with default configuration."""
    return SSDPromptCache(config=SSDCacheConfig(stride=1))


def create_stride_cache(stride: int) -> SSDPromptCache:
    """Create an SSDPromptCache with a specific stride.

    Args:
        stride: Store a snapshot every Nth block boundary.

    Returns:
        Configured SSDPromptCache instance
    """
    return SSDPromptCache(config=SSDCacheConfig(stride=stride))
