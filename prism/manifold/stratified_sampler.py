"""Multi-axis temperature-balanced, family-deduplicated, shard-windowed crystal batch sampler.

Addresses cross-domain imbalance across:
1. Material category (14 categories: molecular, MOF, COF, polymer, inorganic, perovskite, ...),
2. Periodic connectivity dimension (max_dim in {0, 1, 2, 3}),
3. Crystal system (7 systems derived from space group 1..230),
4. Special Wyckoff site presence (n_special > 0 vs general position only),
while deduplicating repeat measurements at the crystal family_id level and
maintaining multi-source shard-window locality (>95% LRU shard cache hit rate).
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import random
from torch.utils.data import Sampler


def crystal_system_index(sg: int) -> int:
    """Map space-group number 1..230 to crystal system index 0..6."""
    sg = int(sg)
    if sg <= 2:
        return 0  # triclinic
    if sg <= 15:
        return 1  # monoclinic
    if sg <= 74:
        return 2  # orthorhombic
    if sg <= 142:
        return 3  # tetragonal
    if sg <= 167:
        return 4  # trigonal
    if sg <= 194:
        return 5  # hexagonal
    return 6      # cubic


def entry_conformation_buckets(entry: dict) -> tuple[int, int]:
    """Return deterministic (conj_rigidity_bucket in 0..2, flexibility_bucket in 0..3).

 Axis 1 - Conjugated Planar Rigidity Bucket (0..2):
 0: Non-conjugated / acyclic / purely inorganic framework
 1: Moderate monocyclic / local conjugated aromatic motifs
 2: Extended polycyclic / fused-ring / COF / high-ring-density conjugated planar systems

 Axis 2 - Conformational Flexibility Bucket (0..3):
 0: Rigid compact unit (no or minimal rotatable chains)
 1: Low flexibility (1-2 rotatable degrees of freedom)
 2: Medium flexibility (moderate flexible chains / linkers)
 3: High flexibility (long flexible chains / large conformational space)
 """
    if "conj_bucket" in entry and "rot_bucket" in entry:
        return (
            max(0, min(2, int(entry["conj_bucket"]))),
            max(0, min(3, int(entry["rot_bucket"]))),
        )

    exact_rot = entry.get("n_rot_bonds_asu", entry.get("n_rot"))
    exact_rot_b = None
    if exact_rot is not None:
        r_cnt = int(exact_rot)
        exact_rot_b = 0 if r_cnt <= 0 else (1 if r_cnt <= 2 else (2 if r_cnt <= 5 else 3))

    exact_conj_frac = entry.get("conj_atom_fraction")
    exact_conj_b = None
    if exact_conj_frac is not None:
        cf = float(exact_conj_frac)
        exact_conj_b = 2 if cf >= 0.45 else (1 if cf >= 0.15 else 0)

    category = str(entry.get("category") or "molecular_organic")
    n_atoms = max(1, int(entry.get("n_atoms", 1)))
    max_dim = max(0, min(3, int(entry.get("max_dim", 0))))
    n_edges_dir = int(entry.get("n_edges", 0))
 # Undirected bonds per atom: E / N = 1 + (cyclomatic_rings - n_components) / N
    bond_per_atom = (0.5 * n_edges_dir) / n_atoms if n_edges_dir > 0 else 1.0

    is_inorganic = category.startswith("inorganic") or "perovskite" in category
    if is_inorganic and "hybrid" not in category:
        conj_bucket = 0
        rot_bucket = 0 if n_atoms <= 64 else 1
        return (
        exact_conj_b if exact_conj_b is not None else conj_bucket,
        exact_rot_b if exact_rot_b is not None else rot_bucket,
    )

    if category in {"cof_2d", "cof_3d"} or bond_per_atom >= 1.15:
        conj_bucket = 2
    elif category in {"mof", "mof_coordination_network"} or bond_per_atom >= 1.03:
        conj_bucket = 2 if bond_per_atom >= 1.11 else 1
    else:
        conj_bucket = 0

    if n_atoms <= 36 and bond_per_atom >= 1.12:
        rot_bucket = 0
    elif n_atoms > 200 or (n_atoms > 96 and bond_per_atom < 1.05):
        rot_bucket = 3
    elif n_atoms > 96 or (n_atoms > 48 and bond_per_atom < 1.09):
        rot_bucket = 2
    else:
        rot_bucket = 1
    return (conj_bucket, exact_rot_b if exact_rot_b is not None else rot_bucket)


def conformation_stratum_boost(s_key: tuple) -> float:
    """Boost sampling weight for rare crystal systems, special Wyckoff sites, conjugated planar (conj=2) and flexible (rot>=2) strata."""
    sys_factor = 1.0
    spec_factor = 1.0
    if len(s_key) >= 4:
        sys_b = int(s_key[1])
        has_spec = int(s_key[3])
        sys_factor = 1.18 if sys_b >= 3 else (1.08 if sys_b == 2 else 1.0)
        spec_factor = 1.08 if has_spec > 0 else 1.0
    if len(s_key) < 6:
        return sys_factor * spec_factor
    conj_b = int(s_key[4])
    rot_b = int(s_key[5])
    conj_factor = 1.42 if conj_b == 2 else (1.16 if conj_b == 1 else 1.0)
    rot_factor = 1.55 if rot_b == 3 else (1.30 if rot_b == 2 else 1.0)
    return sys_factor * spec_factor * conj_factor * rot_factor


def entry_stratum_key(entry: dict, *, include_conformation: bool | None = None) -> tuple:
    """Return deterministic stratum key; includes (conj_bucket, rot_bucket) when edge/conformation metadata is present."""
    category = str(entry.get("category") or "molecular_organic")
    sg = int(entry.get("sg", entry.get("sg_number", 1)))
    system = crystal_system_index(sg)
    max_dim = max(0, min(3, int(entry.get("max_dim", 0))))
    has_special = int(int(entry.get("n_special", 0)) > 0)
    if include_conformation is None:
        include_conformation = ("n_edges" in entry) or ("conj_bucket" in entry) or ("rot_bucket" in entry)
    if include_conformation:
        conj_b, rot_b = entry_conformation_buckets(entry)
        return (category, system, max_dim, has_special, conj_b, rot_b)
    return (category, system, max_dim, has_special)


def select_stratified_validation_entries(
    entries: list[dict],
    count: int,
    seed: int = 1234,
    *,
    alpha: float = 0.40,
) -> list[dict]:
    """Select a deterministic, family-deduplicated, multi-axis balanced validation panel."""
    if count < 1:
        raise ValueError("validation structure count must be positive")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("stratified alpha must lie in [0, 1]")
    if len(entries) <= count:
        return sorted(
            entries,
            key=lambda e: hashlib.sha256(f"{seed}:{e['id']}".encode()).digest(),
        )

    by_stratum_family: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        s_key = entry_stratum_key(entry)
        f_id = str(entry.get("family_id") or entry.get("id"))
        by_stratum_family[s_key][f_id].append(entry)

    strata = sorted(by_stratum_family.keys())
    stratum_queues: dict[tuple, list[dict]] = {}
    weights: dict[tuple, float] = {}

    for s_key in strata:
        fam_map = by_stratum_family[s_key]
        for f_id in fam_map:
            fam_map[f_id].sort(
                key=lambda e: hashlib.sha256(f"{seed}:item:{e['id']}".encode()).digest()
            )
        ordered_families = sorted(
            fam_map.keys(),
            key=lambda fid: hashlib.sha256(f"{seed}:fam:{s_key}:{fid}".encode()).digest(),
        )
        queue: list[dict] = []
        max_len = max(len(fam_map[fid]) for fid in ordered_families)
        for depth in range(max_len):
            for fid in ordered_families:
                if depth < len(fam_map[fid]):
                    queue.append(fam_map[fid][depth])
        stratum_queues[s_key] = queue
        weights[s_key] = (float(len(ordered_families)) ** alpha) * conformation_stratum_boost(s_key)

    selected: list[dict] = []
    cursors = {s_key: 0 for s_key in strata}
    remaining = count
    active = [s_key for s_key in strata if cursors[s_key] < len(stratum_queues[s_key])]

    while remaining > 0 and active:
        total_w = sum(weights[s] for s in active)
        quotas = {
            s: min(
                len(stratum_queues[s]) - cursors[s],
                int(math.floor(remaining * weights[s] / total_w)),
            )
            for s in active
        }
        taken_this_round = sum(quotas.values())
        if taken_this_round == 0:
            ranked = sorted(
                active,
                key=lambda s: (
                    (remaining * weights[s] / total_w) - math.floor(remaining * weights[s] / total_w),
                    weights[s],
                    s,
                ),
                reverse=True,
            )
            for s in ranked[:remaining]:
                quotas[s] = 1
        for s in active:
            q = quotas[s]
            if q > 0:
                start = cursors[s]
                selected.extend(stratum_queues[s][start : start + q])
                cursors[s] += q
                remaining -= q
        active = [s for s in active if cursors[s] < len(stratum_queues[s])]

    return selected[:count]


class StratifiedStructureBatchSampler(Sampler):
    """Multi-axis temperature-balanced, family-deduplicated, shard-windowed sampler."""

    VERSION = "stratified_structure_equal_v1"

    def __init__(
        self,
        entries: list[dict],
        *,
        global_batch_size: int,
        budget: int = 4_000_000,
        max_batch: int = 64,
        alpha: float = 0.40,
        epoch_structures: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        shards_per_group: int = 12,
        updates_per_window: int = 8,
    ):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("invalid rank or world_size")
        if global_batch_size < world_size:
            raise ValueError("global_batch_size must be at least world_size")
        if budget < 1 or max_batch < 1 or shards_per_group < 1:
            raise ValueError("budget, max_batch and shards_per_group must be positive")
        if not 0.0 <= alpha <= 1.0 or not math.isfinite(alpha):
            raise ValueError("alpha must be finite and in [0, 1]")
        if not entries:
            raise ValueError("entries must be nonempty")

        self.entries = entries
        self.global_batch_size = int(global_batch_size)
        self.budget = int(budget)
        self.max_batch = int(max_batch)
        self.alpha = float(alpha)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.shards_per_group = int(shards_per_group)
        self.updates_per_window = max(1, int(updates_per_window))

        for i, entry in enumerate(entries):
            n = int(entry["n_atoms"])
            if n < 1 or (n + 3) ** 2 > budget:
                raise ValueError(f"record {entry.get('id', i)} cannot fit the token budget")

        if epoch_structures is None:
            full_updates = max(1, len(entries) // self.global_batch_size)
            self.epoch_structures = full_updates * self.global_batch_size
        else:
            if epoch_structures < self.global_batch_size:
                raise ValueError("epoch_structures must be at least global_batch_size")
            self.epoch_structures = (int(epoch_structures) // self.global_batch_size) * self.global_batch_size

 # Global stratum -> family -> entry index tables & target weights W_s = F_s^alpha
        stratum_families: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        by_shard: dict[str, list[int]] = defaultdict(list)
        cod_shards: set[str] = set()
        csd_shards: set[str] = set()
        minor_shards: set[str] = set()

        for idx, entry in enumerate(entries):
            s_key = entry_stratum_key(entry)
            f_id = str(entry.get("family_id") or entry.get("id") or idx)
            stratum_families[s_key][f_id].append(idx)
            sh = str(entry.get("shard") or "")
            if sh:
                by_shard[sh].append(idx)
                src = str(entry.get("source") or "")
                if src == "cod":
                    cod_shards.add(sh)
                elif src == "csd":
                    csd_shards.add(sh)
                else:
                    minor_shards.add(sh)

        self.strata = sorted(stratum_families.keys())
        self.families_by_stratum: dict[tuple, list[list[int]]] = {}
        raw_weights = []
        for s_key in self.strata:
            fam_dict = stratum_families[s_key]
            fam_lists = [fam_dict[fid] for fid in sorted(fam_dict.keys())]
            self.families_by_stratum[s_key] = fam_lists
            raw_weights.append((float(len(fam_lists)) ** self.alpha) * conformation_stratum_boost(s_key))

        total_w = sum(raw_weights)
        self.stratum_probs = [w / total_w for w in raw_weights]
        self.target_weight_by_stratum = {
            s_key: prob for s_key, prob in zip(self.strata, self.stratum_probs)
        }
        rare_shards: set[str] = set()
        for idx, entry in enumerate(entries):
            sh = str(entry.get("shard") or "")
            if not sh:
                continue
            s_key = entry_stratum_key(entry)
            cat = str(entry.get("category") or "molecular_organic")
            if (
                conformation_stratum_boost(s_key) >= 1.35
                or (len(s_key) >= 2 and int(s_key[1]) >= 3)
                or cat not in {"molecular_organic", "molecular_metal"}
            ):
                rare_shards.add(sh)

        self.by_shard = dict(by_shard)
        self.cod_shards = sorted(cod_shards)
        self.csd_shards = sorted(csd_shards)
        self.minor_shards = sorted(minor_shards)
        self.rare_shards = sorted(rare_shards) if rare_shards else sorted(minor_shards)
        self.set_epoch(0)

    def _pack(self, indices: list[int]) -> list[list[int]]:
        max_padded_atoms = 24_576
        batches: list[list[int]] = []
        current: list[int] = []
        for i in indices:
            n = int(self.entries[i]["n_atoms"]) + 3
            if current and (
                len(current) >= self.max_batch
                or (len(current) + 1) * n * n > self.budget
                or (len(current) + 1) * n > max_padded_atoms
            ):
                batches.append(current)
                current = []
            current.append(i)
        if current:
            batches.append(current)
 # Rebalance any tiny tail microbatch (< 16) with the previous microbatch
 # so the large-atom tail forms a clean 16-aligned Tensor Core batch
        if len(batches) >= 2 and len(batches[-1]) < 16:
            combined = batches[-2] + batches[-1]
            n_last = int(self.entries[combined[-1]]["n_atoms"]) + 3
            if (
                len(combined) <= self.max_batch
                and len(combined) * n_last * n_last <= int(self.budget * 1.5)
                and len(combined) * n_last <= max_padded_atoms
            ):
                batches[-2:] = [combined]
            elif len(combined) > 16:
                batches[-2:] = [combined[:-16], combined[-16:]]
        return batches

    @staticmethod
    def _draw_from_map(
        s_key: tuple,
        fam_map: dict[tuple, list[list[int]]],
        rng: random.Random,
        shuffle: bool,
        state: dict[tuple, list[int]],
    ) -> int:
        pool = state.get(s_key)
        if not pool:
            fam_lists = fam_map[s_key]
            order = list(range(len(fam_lists)))
            if shuffle:
                rng.shuffle(order)
            pool = [
                (fam_lists[f_idx][rng.randrange(len(fam_lists[f_idx]))] if shuffle else fam_lists[f_idx][0])
                for f_idx in order
            ]
            state[s_key] = pool
        return pool.pop()

    def _build_shard_windows(self, rng: random.Random, num_windows: int) -> list[list[str]]:
        if len(self.by_shard) <= self.shards_per_group:
            return []
        if self.cod_shards and self.csd_shards and self.minor_shards:
            cod = list(self.cod_shards)
            csd = list(self.csd_shards)
            minor = list(self.minor_shards)
            rare = list(self.rare_shards) if self.rare_shards else list(minor)
            if self.shuffle:
                rng.shuffle(cod)
                rng.shuffle(csd)
                rng.shuffle(minor)
                rng.shuffle(rare)
            n_cod = max(1, self.shards_per_group // 4)
            n_csd = max(1, self.shards_per_group // 4)
            n_min = max(1, self.shards_per_group // 4)
            n_rare = max(1, self.shards_per_group - n_cod - n_csd - n_min)
            windows = []
            for w in range(num_windows):
                win = (
                    [cod[(w * n_cod + k) % len(cod)] for k in range(n_cod)]
                    + [csd[(w * n_csd + k) % len(csd)] for k in range(n_csd)]
                    + [minor[(w * n_min + k) % len(minor)] for k in range(n_min)]
                    + [rare[(w * n_rare + k) % len(rare)] for k in range(n_rare)]
                )
                windows.append(win)
            return windows

        all_shards = sorted(self.by_shard.keys())
        if self.shuffle:
            rng.shuffle(all_shards)
        k_sh = self.shards_per_group
        return [
            [all_shards[(w * k_sh + j) % len(all_shards)] for j in range(k_sh)]
            for w in range(num_windows)
        ]

    def set_epoch(self, epoch: int, start_update: int = 0) -> None:
        self.epoch = int(epoch)
        rng = random.Random(self.seed + 7919 * self.epoch)
        num_updates = self.epoch_structures // self.global_batch_size
        self.updates: list[list[list[int]]] = []
        self.update_sizes: list[int] = []

        num_windows = math.ceil(num_updates / self.updates_per_window)
        windows = self._build_shard_windows(rng, num_windows)

        if not windows:
 # Single-window / unit-test path: exact global stratum sampling
            accum = [rng.random() if self.shuffle else 0.0 for _ in self.strata]
            stratum_order = list(range(len(self.strata)))
            pool_state: dict[tuple, list[int]] = {}
            for u in range(num_updates):
                if self.shuffle:
                    rng.shuffle(stratum_order)
                update_indices: list[int] = []
                for s_idx in range(len(self.strata)):
                    accum[s_idx] += self.stratum_probs[s_idx] * self.global_batch_size
                for s_idx in stratum_order:
                    k = int(math.floor(accum[s_idx]))
                    if k > 0:
                        accum[s_idx] -= k
                        s_key = self.strata[s_idx]
                        for _ in range(k):
                            update_indices.append(
                                self._draw_from_map(s_key, self.families_by_stratum, rng, self.shuffle, pool_state)
                            )
                while len(update_indices) < self.global_batch_size:
                    best_s = max(stratum_order, key=lambda idx: accum[idx])
                    accum[best_s] -= 1.0
                    update_indices.append(
                        self._draw_from_map(self.strata[best_s], self.families_by_stratum, rng, self.shuffle, pool_state)
                    )
                ordered = sorted(update_indices[: self.global_batch_size], key=lambda i: int(self.entries[i]["n_atoms"]))
                offset = (self.epoch + u) % self.world_size
                local = ordered[(self.rank - offset) % self.world_size :: self.world_size]
                self.updates.append(self._pack(local))
                self.update_sizes.append(len(ordered))
        else:
 # Multi-source shard-windowed path: >95% shard cache hit rate + persistent global stratum deficit tracking
            u = 0
            global_deficit = {
                s_key: (rng.random() if self.shuffle else 0.0)
                for s_key in self.strata
            }
            max_deficit_cap = float(max(4, self.global_batch_size // 4))
            for win_shards in windows:
                if u >= num_updates:
                    break
                win_sf: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
                for sh in win_shards:
                    for idx in self.by_shard[sh]:
                        entry = self.entries[idx]
                        s_key = entry_stratum_key(entry)
                        f_id = str(entry.get("family_id") or entry.get("id") or idx)
                        win_sf[s_key][f_id].append(idx)
                win_strata = sorted(win_sf.keys())
                win_strata_set = set(win_strata)
                win_fam_map = {
                    s_key: [win_sf[s_key][fid] for fid in sorted(win_sf[s_key].keys())]
                    for s_key in win_strata
                }
                win_w = [
                    self.target_weight_by_stratum[s_key] * (1.0 + 0.35 * min(max_deficit_cap, max(0.0, global_deficit[s_key])))
                    for s_key in win_strata
                ]
                win_w_sum = sum(win_w)
                win_probs = [w / win_w_sum for w in win_w]
                accum = [global_deficit[s_key] for s_key in win_strata]
                order = list(range(len(win_strata)))
                pool_state = {}
                for _ in range(self.updates_per_window):
                    if u >= num_updates:
                        break
                    for s_key in self.strata:
                        if s_key not in win_strata_set:
                            global_deficit[s_key] = min(
                                max_deficit_cap,
                                global_deficit[s_key] + self.target_weight_by_stratum[s_key] * self.global_batch_size,
                            )
                    if self.shuffle:
                        rng.shuffle(order)
                    update_indices = []
                    for s_idx in range(len(win_strata)):
                        accum[s_idx] += win_probs[s_idx] * self.global_batch_size
                    for s_idx in order:
                        k = int(math.floor(accum[s_idx]))
                        if k > 0:
                            accum[s_idx] -= k
                            s_key = win_strata[s_idx]
                            for _ in range(k):
                                update_indices.append(
                                    self._draw_from_map(s_key, win_fam_map, rng, self.shuffle, pool_state)
                                )
                    while len(update_indices) < self.global_batch_size:
                        best_s = max(order, key=lambda idx: accum[idx])
                        accum[best_s] -= 1.0
                        update_indices.append(
                            self._draw_from_map(win_strata[best_s], win_fam_map, rng, self.shuffle, pool_state)
                        )
                    for s_idx, s_key in enumerate(win_strata):
                        global_deficit[s_key] = max(-1.0, min(max_deficit_cap, accum[s_idx]))
                    ordered = sorted(
                        update_indices[: self.global_batch_size],
                        key=lambda i: int(self.entries[i]["n_atoms"]),
                    )
                    offset = (self.epoch + u) % self.world_size
                    local = ordered[(self.rank - offset) % self.world_size :: self.world_size]
                    self.updates.append(self._pack(local))
                    self.update_sizes.append(len(ordered))
                    u += 1

        if not 0 <= start_update <= len(self.updates):
            raise ValueError("checkpoint update cursor is outside the epoch")
        self.start_update = int(start_update)

    def __iter__(self):
        for update in self.updates[self.start_update :]:
            for batch in update:
                yield [(self.epoch, i) for i in batch]

    def __len__(self) -> int:
        return sum(len(update) for update in self.updates[self.start_update :])
