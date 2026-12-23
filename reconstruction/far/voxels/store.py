from __future__ import annotations

import os
import sqlite3
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch

from far.voxels.grid import voxel_linear_keys

DEFAULT_CACHE_BYTES = 8 * 1024**3
CACHE_MEMORY_FRACTION = 0.25


def default_cache_bytes() -> int:
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_AVPHYS_PAGES")
        available = int(page_size) * int(pages)
    except (AttributeError, ValueError, OSError):
        return 1024**3
    return int(min(DEFAULT_CACHE_BYTES, available * CACHE_MEMORY_FRACTION))


@dataclass(frozen=True)
class VoxelStoreConfig:
    latent_dim: int
    voxel_size_m: float = 2.0
    block_edge_m: float = 10.0
    cache_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {self.latent_dim}")
        if self.voxel_size_m <= 0:
            raise ValueError(f"voxel_size_m must be positive, got {self.voxel_size_m}")
        if self.block_edge_m <= 0:
            raise ValueError(f"block_edge_m must be positive, got {self.block_edge_m}")
        ratio = self.block_edge_m / self.voxel_size_m
        if abs(ratio - round(ratio)) > 1e-09:
            raise ValueError(
                f"block_edge_m {self.block_edge_m} must be a whole number of {self.voxel_size_m} m voxels, got {ratio}"
            )
        if self.cache_bytes is not None and self.cache_bytes <= 0:
            raise ValueError("cache_bytes must be positive when set")

    @property
    def voxels_per_block_axis(self) -> int:
        return int(round(self.block_edge_m / self.voxel_size_m))

    @property
    def effective_cache_bytes(self) -> int:
        return default_cache_bytes() if self.cache_bytes is None else int(self.cache_bytes)


@dataclass
class ActiveVoxelSet:
    indices: torch.Tensor
    features: torch.Tensor
    history_only: torch.Tensor
    dropped_history: int = 0
    dropped_live: int = 0
    blocks_queried: int = 0
    blocks_found: int = 0

    def __len__(self) -> int:
        return int(self.indices.shape[0])


class GlobalVoxelStore:
    """A flight-local block map backed by SQLite with a bounded host cache.

    The ledger holds a separate contribution for each overlapping frame.
    Queries subtract those entries before fusing the current window.
    """

    def __init__(self, config: VoxelStoreConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._cache: OrderedDict[
            tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = OrderedDict()
        self._cache_bytes = 0
        self._temporary_dir = tempfile.TemporaryDirectory(prefix="far_voxels_")
        database = os.path.join(self._temporary_dir.name, "map.sqlite")
        self._connection = sqlite3.connect(database, check_same_thread=False)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS blocks (
                bx INTEGER NOT NULL,
                by INTEGER NOT NULL,
                bz INTEGER NOT NULL,
                voxels INTEGER NOT NULL,
                keys BLOB NOT NULL,
                indices BLOB NOT NULL,
                feature_sum BLOB NOT NULL,
                weight_sum BLOB NOT NULL,
                last_window INTEGER NOT NULL,
                PRIMARY KEY (bx, by, bz)
            )
            """
        )
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS processed (window_id TEXT PRIMARY KEY)"
        )
        self._connection.commit()
        self._frame_ledger: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._window_counter = 0

    def block_of(self, indices: torch.Tensor) -> torch.Tensor:
        return torch.div(indices, self.config.voxels_per_block_axis, rounding_mode="floor")

    def _block_bytes(self, payload: tuple[np.ndarray, ...]) -> int:
        return int(sum((array.nbytes for array in payload)))

    def _evict_if_needed(self) -> None:
        budget = self.config.effective_cache_bytes
        while self._cache_bytes > budget and len(self._cache) > 1:
            (key, payload) = self._cache.popitem(last=False)
            self._cache_bytes -= self._block_bytes(payload)

    def _cache_put(self, key: tuple[int, int, int], payload: tuple[np.ndarray, ...]) -> None:
        existing = self._cache.pop(key, None)
        if existing is not None:
            self._cache_bytes -= self._block_bytes(existing)
        self._cache[key] = payload
        self._cache_bytes += self._block_bytes(payload)
        self._evict_if_needed()

    def _load_block(
        self, key: tuple[int, int, int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        with self._lock:
            row = self._connection.execute(
                "SELECT voxels, keys, indices, feature_sum, weight_sum FROM blocks WHERE bx=? AND by=? AND bz=?",
                key,
            ).fetchone()
        if row is None:
            return None
        (count, keys_blob, indices_blob, sum_blob, weight_blob) = row
        payload = (
            np.frombuffer(keys_blob, dtype=np.int64).copy(),
            np.frombuffer(indices_blob, dtype=np.int64).reshape(int(count), 3).copy(),
            np.frombuffer(sum_blob, dtype=np.float32)
            .reshape(int(count), self.config.latent_dim)
            .copy(),
            np.frombuffer(weight_blob, dtype=np.float32).copy(),
        )
        self._cache_put(key, payload)
        return payload

    def _persist(
        self, key: tuple[int, int, int], payload: tuple[np.ndarray, ...], *, window_counter: int
    ) -> None:
        (keys, indices, feature_sum, weight_sum) = payload
        with self._lock:
            try:
                self._connection.execute(
                    "INSERT OR REPLACE INTO blocks (bx, by, bz, voxels, keys, indices, feature_sum, weight_sum, last_window) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        int(key[0]),
                        int(key[1]),
                        int(key[2]),
                        int(keys.shape[0]),
                        np.ascontiguousarray(keys, dtype=np.int64).tobytes(),
                        np.ascontiguousarray(indices, dtype=np.int64).tobytes(),
                        np.ascontiguousarray(feature_sum, dtype=np.float32).tobytes(),
                        np.ascontiguousarray(weight_sum, dtype=np.float32).tobytes(),
                        int(window_counter),
                    ),
                )
            except sqlite3.OperationalError as error:
                if "full" in str(error).lower() or "disk" in str(error).lower():
                    raise RuntimeError(
                        "Writing the voxel map failed. Check available space in TMPDIR."
                    ) from error
                raise

    def close(self) -> None:
        with self._lock:
            self._connection.commit()
            self._connection.close()
        self._temporary_dir.cleanup()

    def __len__(self) -> int:
        with self._lock:
            row = self._connection.execute("SELECT COALESCE(SUM(voxels), 0) FROM blocks").fetchone()
        return int(row[0])

    def prepare_active(
        self,
        *,
        live_indices: torch.Tensor,
        live_feature_sum: torch.Tensor,
        live_weight_sum: torch.Tensor,
        overlap_frame_ids: tuple[int, ...] = (),
        budget: int,
    ) -> ActiveVoxelSet:
        if budget <= 0:
            raise ValueError(f"budget must be positive, got {budget}")
        device = live_feature_sum.device
        dtype = live_feature_sum.dtype
        if live_indices.shape[0] != live_feature_sum.shape[0]:
            raise ValueError("live indices and features must have matching length")
        if live_feature_sum.shape[-1] != self.config.latent_dim:
            raise ValueError(
                f"live features are {live_feature_sum.shape[-1]} wide, the store holds {self.config.latent_dim}"
            )
        live_keys = voxel_linear_keys(live_indices)
        blocks = torch.unique(self.block_of(live_indices), dim=0)
        blocks_queried = int(blocks.shape[0])
        history_keys: list[np.ndarray] = []
        history_indices: list[np.ndarray] = []
        history_sum: list[np.ndarray] = []
        history_weight: list[np.ndarray] = []
        history_block: list[np.ndarray] = []
        history_recency: list[np.ndarray] = []
        found = 0
        for block in blocks.tolist():
            key = (int(block[0]), int(block[1]), int(block[2]))
            payload = self._load_block(key)
            if payload is None:
                continue
            found += 1
            (keys, indices, sums, weights) = payload
            history_keys.append(keys)
            history_indices.append(indices)
            history_sum.append(sums)
            history_weight.append(weights)
            history_block.append(np.full(keys.shape[0], found - 1, dtype=np.int64))
            history_recency.append(
                np.full(keys.shape[0], self._last_window_of(key), dtype=np.int64)
            )
        if history_keys:
            packed_keys = torch.from_numpy(np.concatenate(history_keys)).to(device)
            packed_indices = torch.from_numpy(np.concatenate(history_indices)).to(device)
            packed_sum = torch.from_numpy(np.concatenate(history_sum)).to(
                device=device, dtype=dtype
            )
            packed_weight = torch.from_numpy(np.concatenate(history_weight)).to(
                device=device, dtype=dtype
            )
            packed_block = torch.from_numpy(np.concatenate(history_block)).to(device)
            packed_recency = torch.from_numpy(np.concatenate(history_recency)).to(device)
            (packed_sum, packed_weight) = self._subtract_overlap(
                packed_keys, packed_sum, packed_weight, overlap_frame_ids
            )
            alive = packed_weight > 1e-09
            packed_keys = packed_keys[alive]
            packed_indices = packed_indices[alive]
            packed_sum = packed_sum[alive]
            packed_weight = packed_weight[alive]
            packed_block = packed_block[alive]
            packed_recency = packed_recency[alive]
        else:
            packed_keys = torch.zeros(0, dtype=torch.int64, device=device)
            packed_indices = torch.zeros(0, 3, dtype=torch.int64, device=device)
            packed_sum = torch.zeros(0, self.config.latent_dim, dtype=dtype, device=device)
            packed_weight = torch.zeros(0, dtype=dtype, device=device)
            packed_block = torch.zeros(0, dtype=torch.int64, device=device)
            packed_recency = torch.zeros(0, dtype=torch.int64, device=device)
        combined_keys = torch.cat((live_keys, packed_keys))
        (unique_keys, inverse) = torch.unique(combined_keys, return_inverse=True)
        total = int(unique_keys.numel())
        summed = live_feature_sum.new_zeros(total, self.config.latent_dim)
        summed.index_add_(0, inverse, torch.cat((live_feature_sum, packed_sum), dim=0))
        weighted = live_weight_sum.new_zeros(total)
        weighted.index_add_(0, inverse, torch.cat((live_weight_sum, packed_weight), dim=0))
        all_indices = torch.cat((live_indices, packed_indices), dim=0)
        first_slot = torch.zeros(total, dtype=torch.int64, device=device)
        first_slot.scatter_reduce_(
            0,
            inverse,
            torch.arange(inverse.numel(), device=device),
            reduce="amin",
            include_self=False,
        )
        indices = all_indices[first_slot]
        live_flag = torch.zeros(total, dtype=torch.bool, device=device)
        live_flag[inverse[: live_keys.numel()]] = True
        history_only = ~live_flag
        features = summed / weighted.clamp_min(1e-06).unsqueeze(-1)
        dropped_history = 0
        dropped_live = 0
        if total > budget:
            keep_live = torch.nonzero(live_flag, as_tuple=False).squeeze(-1)
            if keep_live.numel() > budget:
                dropped_live = int(keep_live.numel() - budget)
                keep = keep_live[:budget]
            else:
                room = budget - int(keep_live.numel())
                spare = torch.nonzero(history_only, as_tuple=False).squeeze(-1)
                chosen = self._round_robin_history(
                    spare,
                    inverse=inverse,
                    live_count=int(live_keys.numel()),
                    block_of_history=packed_block,
                    recency=packed_recency,
                    keys=unique_keys,
                    room=room,
                )
                dropped_history = int(spare.numel() - chosen.numel())
                keep = torch.sort(torch.cat((keep_live, chosen))).values
            indices = indices[keep]
            features = features[keep]
            history_only = history_only[keep]
        return ActiveVoxelSet(
            indices=indices,
            features=features,
            history_only=history_only,
            dropped_history=dropped_history,
            dropped_live=dropped_live,
            blocks_queried=blocks_queried,
            blocks_found=found,
        )

    def _round_robin_history(
        self,
        candidates: torch.Tensor,
        *,
        inverse: torch.Tensor,
        live_count: int,
        block_of_history: torch.Tensor,
        recency: torch.Tensor,
        keys: torch.Tensor,
        room: int,
    ) -> torch.Tensor:
        if room <= 0 or candidates.numel() == 0:
            return candidates[:0]
        slot_block = torch.full((int(keys.numel()),), -1, dtype=torch.int64, device=keys.device)
        slot_recency = torch.zeros(int(keys.numel()), dtype=torch.int64, device=keys.device)
        history_slots = inverse[live_count:]
        if history_slots.numel():
            slot_block[history_slots] = block_of_history
            slot_recency[history_slots] = recency
        order = torch.argsort(
            slot_recency[candidates] * (int(keys.max()) - int(keys.min()) + 2) * -1
            + (keys[candidates] - keys.min())
        )
        candidates = candidates[order]
        buckets: dict[int, list[int]] = {}
        for candidate in candidates.tolist():
            buckets.setdefault(int(slot_block[candidate]), []).append(candidate)
        chosen: list[int] = []
        bucket_keys = sorted(buckets)
        position = 0
        while len(chosen) < room:
            progressed = False
            for bucket in bucket_keys:
                members = buckets[bucket]
                if position < len(members):
                    chosen.append(members[position])
                    progressed = True
                    if len(chosen) >= room:
                        break
            if not progressed:
                break
            position += 1
        return torch.tensor(chosen, dtype=torch.int64, device=candidates.device)

    def _subtract_overlap(
        self,
        keys: torch.Tensor,
        feature_sum: torch.Tensor,
        weight_sum: torch.Tensor,
        overlap_frame_ids: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not overlap_frame_ids:
            return (feature_sum, weight_sum)
        device = feature_sum.device
        adjusted_sum = feature_sum.clone()
        adjusted_weight = weight_sum.clone()
        order = torch.argsort(keys)
        sorted_keys = keys[order]
        for frame_id in overlap_frame_ids:
            entry = self._frame_ledger.get(int(frame_id))
            if entry is None:
                continue
            (ledger_keys, ledger_sum, ledger_weight) = entry
            ledger_keys_t = torch.from_numpy(ledger_keys).to(device)
            positions = torch.searchsorted(sorted_keys, ledger_keys_t)
            clamped = positions.clamp_max(max(sorted_keys.numel() - 1, 0))
            matched = (sorted_keys.numel() > 0) & (sorted_keys[clamped] == ledger_keys_t)
            if not bool(matched.any()):
                continue
            slots = order[clamped[matched]]
            adjusted_sum.index_add_(
                0,
                slots,
                -torch.from_numpy(ledger_sum).to(device=device, dtype=adjusted_sum.dtype)[matched],
            )
            adjusted_weight.index_add_(
                0,
                slots,
                -torch.from_numpy(ledger_weight).to(device=device, dtype=adjusted_weight.dtype)[
                    matched
                ],
            )
        return (adjusted_sum, adjusted_weight.clamp_min(0.0))

    def _last_window_of(self, key: tuple[int, int, int]) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT last_window FROM blocks WHERE bx=? AND by=? AND bz=?", key
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def contains_frame(self, key):
        return key in self._frame_ledger

    def commit_new_frames(
        self,
        *,
        per_frame: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        window_id: str,
        frame_ids: tuple[int, ...],
    ) -> int:
        with self._lock:
            already = self._connection.execute(
                "SELECT 1 FROM processed WHERE window_id=?", (window_id,)
            ).fetchone()
        if already is not None:
            return 0
        window_counter = self._window_counter + 1
        committed = 0
        frame_ledger: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        block_updates: dict[tuple[int, int, int], dict[int, tuple[np.ndarray, float]]] = {}
        for frame_id, (indices, feature_sum, weight_sum) in per_frame.items():
            if indices.shape[0] == 0:
                continue
            indices_np = indices.detach().to("cpu", torch.int64).numpy()
            sum_np = feature_sum.detach().to("cpu", torch.float32).numpy()
            weight_np = weight_sum.detach().to("cpu", torch.float32).numpy()
            keys_np = voxel_linear_keys(torch.from_numpy(indices_np)).numpy()
            order = np.argsort(keys_np)
            frame_ledger[int(frame_id)] = (keys_np[order], sum_np[order], weight_np[order])
            blocks = np.floor(indices_np / self.config.voxels_per_block_axis).astype(np.int64)
            for row in range(indices_np.shape[0]):
                key = (int(blocks[row, 0]), int(blocks[row, 1]), int(blocks[row, 2]))
                voxel = int(keys_np[row])
                bucket = block_updates.setdefault(key, {})
                existing = bucket.get(voxel)
                if existing is None:
                    bucket[voxel] = (sum_np[row].copy(), float(weight_np[row]))
                else:
                    bucket[voxel] = (existing[0] + sum_np[row], existing[1] + float(weight_np[row]))
                committed += 1
        try:
            staged: dict[tuple[int, int, int], tuple[np.ndarray, ...]] = {}
            for key, updates in block_updates.items():
                payload = self._load_block(key)
                if payload is None:
                    keys = np.array(sorted(updates), dtype=np.int64)
                    indices = _indices_from_keys(keys)
                    sums = np.stack([updates[int(value)][0] for value in keys]).astype(np.float32)
                    weights = np.array([updates[int(value)][1] for value in keys], dtype=np.float32)
                else:
                    (keys, indices, sums, weights) = (array.copy() for array in payload)
                    fresh_keys = []
                    for voxel, (delta_sum, delta_weight) in updates.items():
                        position = int(np.searchsorted(keys, voxel))
                        if position < keys.shape[0] and int(keys[position]) == voxel:
                            sums[position] += delta_sum
                            weights[position] += delta_weight
                        else:
                            fresh_keys.append(voxel)
                    if fresh_keys:
                        fresh = np.array(sorted(fresh_keys), dtype=np.int64)
                        keys = np.concatenate((keys, fresh))
                        indices = np.concatenate((indices, _indices_from_keys(fresh)))
                        sums = np.concatenate(
                            (
                                sums,
                                np.stack([updates[int(value)][0] for value in fresh]).astype(
                                    np.float32
                                ),
                            )
                        )
                        weights = np.concatenate(
                            (
                                weights,
                                np.array(
                                    [updates[int(value)][1] for value in fresh], dtype=np.float32
                                ),
                            )
                        )
                        order = np.argsort(keys)
                        (keys, indices, sums, weights) = (
                            keys[order],
                            indices[order],
                            sums[order],
                            weights[order],
                        )
                updated = (keys, indices, sums, weights)
                self._persist(key, updated, window_counter=window_counter)
                staged[key] = updated
            with self._lock:
                self._connection.execute(
                    "INSERT OR REPLACE INTO processed (window_id) VALUES (?)", (window_id,)
                )
                self._connection.commit()
        except Exception:
            with self._lock:
                self._connection.rollback()
            raise
        for key, payload in staged.items():
            self._cache_put(key, payload)
        # A stride-one window may still contain frames from several commits.
        # Retain all shared contributions until their frames leave the window.
        self._frame_ledger.update(frame_ledger)
        self._frame_ledger = {k: v for k, v in self._frame_ledger.items() if k in frame_ids}
        self._window_counter = window_counter
        return committed


def _indices_from_keys(keys: np.ndarray) -> np.ndarray:
    from far.voxels.grid import KEY_BITS_PER_AXIS

    stride = 1 << KEY_BITS_PER_AXIS
    offset = 1 << KEY_BITS_PER_AXIS - 1
    remaining = keys.astype(np.int64)
    z = remaining % stride
    remaining = remaining // stride
    y = remaining % stride
    x = remaining // stride
    return np.stack((x - offset, y - offset, z - offset), axis=-1)
