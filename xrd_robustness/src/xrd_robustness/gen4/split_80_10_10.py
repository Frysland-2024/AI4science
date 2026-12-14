"""Strict parent-grouped 80/10/10 split, conventional lattice extraction, and Gen4 mmap cache.

Protects all frozen V11/Gen3 70/15/15 split files (read-only inputs only) and produces
an isolated, versioned Gen4 80/10/10 split stratified by (crystal_system, spacegroup)
with zero cross-split parent_id or material_id overlap.

Supports future multi-source ingestion (e.g. strict-deduplicated COD natural minerals)
through the ``source`` field and parent-fingerprint grouping key.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .panel import Gen4Row

CLASSES = ("triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic")
REFLECTION_DTYPE = np.dtype([("hkl", "<i4", (3,)), ("mult", "<i4"), ("d", "<f8"), ("fsq", "<f8")])
MAX_SHARD_REFLECTIONS = 2_000_000


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ParentRecord:
    parent_id: str
    material_id: str
    crystal_system: str
    spacegroup_number: int
    lattice_params: tuple[float, float, float, float, float, float]
    lp_source: str
    source: str = "MP_OpenData_2024-02-29"
    formula: str = ""
    legacy_v11_split: str = ""


def assign_stratified_parent_split(
    records: Sequence[ParentRecord],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 20261209,
    min_sg_stratum: int = 10,
) -> dict[str, str]:
    """Deterministically assign each unique parent_id to train/validation/test with strict grouping.

    Stratifies by (crystal_system, spacegroup_number) for space groups with at least
    ``min_sg_stratum`` parents, and pools rarer space groups within their crystal system.
    Guarantees zero parent_id overlap and exact 80/10/10 global proportions.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1.0")
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("split ratios must be strictly positive")

    parent_ids = [r.parent_id for r in records]
    mat_ids = [r.material_id for r in records]
    if len(set(parent_ids)) != len(records):
        raise ValueError("duplicate parent_id passed to assign_stratified_parent_split")
    if len(set(mat_ids)) != len(records):
        raise ValueError("duplicate material_id passed to assign_stratified_parent_split")

    sg_counts = Counter((r.crystal_system, r.spacegroup_number) for r in records)
    strata: dict[tuple[str, int], list[ParentRecord]] = defaultdict(list)
    for r in records:
        key = (r.crystal_system, r.spacegroup_number) if sg_counts[(r.crystal_system, r.spacegroup_number)] >= min_sg_stratum else (r.crystal_system, -1)
        strata[key].append(r)

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 801010]))
    assignments: dict[str, str] = {}

    # Fractional remainder tracking keeps global split totals within +/-1 of exact ratios.
    rem_val = 0.0
    rem_test = 0.0
    for key in sorted(strata.keys()):
        group = sorted(strata[key], key=lambda x: (x.parent_id, x.material_id))
        perm = rng.permutation(len(group))
        shuffled = [group[int(i)] for i in perm]
        n = len(shuffled)

        exact_val = n * val_ratio + rem_val
        n_val = int(math.floor(exact_val + 1e-12))
        rem_val = exact_val - n_val

        exact_test = n * test_ratio + rem_test
        n_test = int(math.floor(exact_test + 1e-12))
        rem_test = exact_test - n_test

        if n_val + n_test > n:
            n_test = max(0, n - n_val)
        n_train = n - n_val - n_test

        for r in shuffled[:n_train]:
            assignments[r.parent_id] = "train"
        for r in shuffled[n_train : n_train + n_val]:
            assignments[r.parent_id] = "validation"
        for r in shuffled[n_train + n_val :]:
            assignments[r.parent_id] = "test"

    if len(assignments) != len(records):
        raise RuntimeError("split assignment count mismatch")
    return assignments


def lattice_matrix_to_params(M: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Convert 3x3 row-vector lattice matrix to (a, b, c, alpha, beta, gamma)."""
    a = float(np.linalg.norm(M[0]))
    b = float(np.linalg.norm(M[1]))
    c = float(np.linalg.norm(M[2]))
    al = math.degrees(math.acos(float(np.clip(np.dot(M[1], M[2]) / (b * c), -1.0, 1.0))))
    be = math.degrees(math.acos(float(np.clip(np.dot(M[0], M[2]) / (a * c), -1.0, 1.0))))
    ga = math.degrees(math.acos(float(np.clip(np.dot(M[0], M[1]) / (a * b), -1.0, 1.0))))
    return (a, b, c, al, be, ga)


def extract_conventional_lattice(structure_dict: dict, z_map: dict[str, int]) -> tuple[tuple[float, ...], str]:
    """Extract conventional cell (a, b, c, alpha, beta, gamma) via spglib with safe raw fallback."""
    import spglib

    lat = structure_dict["lattice"]
    M = np.asarray(lat["matrix"], dtype=np.float64)
    sites = structure_dict["sites"]
    coords = np.asarray([s["abc"] for s in sites], dtype=np.float64)
    nums = np.asarray([z_map[s["species"][0]["element"]] for s in sites], dtype=np.int32)
    for symprec in (0.1, 1e-2, 1e-3):
        try:
            res = spglib.standardize_cell((M, coords, nums), to_primitive=False, no_idealize=False, symprec=symprec)
            if res is not None:
                params = lattice_matrix_to_params(np.asarray(res[0], dtype=np.float64))
                if all(math.isfinite(v) and v > 0.0 for v in params):
                    return params, f"spglib_conventional_symprec_{symprec}"
        except (ValueError, TypeError, RuntimeError):
            continue
    raw = (
        float(lat["a"]),
        float(lat["b"]),
        float(lat["c"]),
        float(lat["alpha"]),
        float(lat["beta"]),
        float(lat["gamma"]),
    )
    return raw, "raw_lattice_fallback"


def build_gen4_split_from_v11_archives(
    v11_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261209,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> dict:
    """Read frozen V11 archives (read-only), extract conventional cells, and emit Gen4 80/10/10 split."""
    from pymatgen.core import Element

    z_map = {e.symbol: int(e.Z) for e in Element}
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_names = ("train_structures.jsonl.gz", "validation_structures.jsonl.gz", "test_structures.jsonl.gz")
    source_hashes = {fn: file_sha256(v11_dir / fn) for fn in archive_names}

    # Deduplicate to canonical parent (lexicographically smallest material_id), preserving aliases.
    canonical: dict[str, dict] = {}
    aliases: list[dict] = []
    raw_count = 0
    for fn in archive_names:
        with gzip.open(v11_dir / fn, "rt", encoding="utf-8") as f:
            for line in f:
                raw_count += 1
                o = json.loads(line)
                pid = o["parent_structure_id"]
                mid = o["material_id"]
                cs = o["crystal_system"]
                sg = int(o["spacegroup_number"])
                if cs not in CLASSES or not 1 <= sg <= 230:
                    raise ValueError(f"invalid label in {fn}: {mid} cs={cs} sg={sg}")
                prev = canonical.get(pid)
                if prev is not None:
                    if prev["crystal_system"] != cs:
                        raise ValueError(f"crystal_system conflict on parent {pid}")
                    if mid < prev["material_id"]:
                        aliases.append({"parent_id": pid, "alias_material_id": prev["material_id"], "canonical_material_id": mid})
                        canonical[pid] = o
                    else:
                        aliases.append({"parent_id": pid, "alias_material_id": mid, "canonical_material_id": prev["material_id"]})
                else:
                    canonical[pid] = o

    records: list[ParentRecord] = []
    lp_sources = Counter()
    for pid in sorted(canonical.keys()):
        o = canonical[pid]
        lp, lp_src = extract_conventional_lattice(o["structure"], z_map)
        lp_sources[lp_src] += 1
        records.append(
            ParentRecord(
                parent_id=pid,
                material_id=o["material_id"],
                crystal_system=o["crystal_system"],
                spacegroup_number=int(o["spacegroup_number"]),
                lattice_params=tuple(float(v) for v in lp),
                lp_source=lp_src,
                source=str(o.get("source", "MP_OpenData_2024-02-29")),
                formula=str(o.get("formula", "")),
                legacy_v11_split=str(o.get("split", "")),
            )
        )

    assignments = assign_stratified_parent_split(
        records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    # Verify strict zero-overlap invariants across splits
    split_parents: dict[str, set[str]] = defaultdict(set)
    split_mids: dict[str, set[str]] = defaultdict(set)
    split_classes: dict[str, Counter] = defaultdict(Counter)
    split_sgs: dict[str, set[int]] = defaultdict(set)

    manifest_path = out_dir / "gen4_parents_80_10_10.jsonl.gz"
    sorted_records = sorted(records, key=lambda r: (assignments[r.parent_id], r.material_id))
    with gzip.open(manifest_path, "wt", encoding="utf-8", newline="\n") as out:
        for r in sorted_records:
            sp = assignments[r.parent_id]
            split_parents[sp].add(r.parent_id)
            split_mids[sp].add(r.material_id)
            split_classes[sp][r.crystal_system] += 1
            split_sgs[sp].add(r.spacegroup_number)
            row = {
                "parent_id": r.parent_id,
                "material_id": r.material_id,
                "split": sp,
                "crystal_system": r.crystal_system,
                "label_cs": CLASSES.index(r.crystal_system),
                "spacegroup_number": r.spacegroup_number,
                "label_sg": r.spacegroup_number - 1,
                "lattice_params": [round(v, 6) for v in r.lattice_params],
                "lp_source": r.lp_source,
                "source": r.source,
                "formula": r.formula,
                "legacy_v11_split": r.legacy_v11_split,
            }
            out.write(json.dumps(row, separators=(",", ":")) + "\n")

    # Assert disjointness across all split pairs
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not (split_parents[a] & split_parents[b]), f"parent overlap between {a} and {b}"
        assert not (split_mids[a] & split_mids[b]), f"material_id overlap between {a} and {b}"

    receipt = {
        "schema": "ai4science.gen4.split_80_10_10.v1",
        "seed": int(seed),
        "ratios": {"train": train_ratio, "validation": val_ratio, "test": test_ratio},
        "raw_archive_rows": raw_count,
        "canonical_parents": len(records),
        "duplicate_aliases_excluded": len(aliases),
        "counts": {sp: len(split_parents[sp]) for sp in ("train", "validation", "test")},
        "class_counts": {sp: dict(sorted(split_classes[sp].items())) for sp in ("train", "validation", "test")},
        "unique_spacegroups_per_split": {sp: len(split_sgs[sp]) for sp in ("train", "validation", "test")},
        "lp_extraction_sources": dict(lp_sources),
        "source_archives_sha256": source_hashes,
        "manifest_file": manifest_path.name,
        "manifest_sha256": file_sha256(manifest_path),
        "zero_parent_overlap_verified": True,
        "zero_material_id_overlap_verified": True,
        "frozen_v11_split_untouched": True,
    }
    (out_dir / "SPLIT_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (out_dir / "aliases.json").write_text(json.dumps(aliases, indent=2) + "\n", encoding="utf-8")
    return receipt


def repack_gen4_trainval_cache(
    gen4_manifest_path: Path,
    gen3_trainval_pack_dir: Path,
    gen3_test_cpu_cache_dir: Path,
    dest_dir: Path,
) -> dict:
    """Build lossless Gen4 mmap reflection cache for ONLY the new 80/10/10 Train + Validation splits.

    Reuses the already-verified GSAS-II v5.5.2 reflection calculations from Gen3's packed
    train+val store (131,723 parents) and Gen3's post-freeze test CPU cache (23,245 parents).
    Strictly excludes all 15,497 Gen4 Test parents so held-out Test is never accessible here.
    """
    if dest_dir.exists():
        raise FileExistsError(f"destination already exists: {dest_dir}")

    # Load Gen4 80/10/10 train + validation rows only
    gen4_rows: list[dict] = []
    excluded_test = 0
    with gzip.open(gen4_manifest_path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] in ("train", "validation"):
                gen4_rows.append(r)
            elif r["split"] == "test":
                excluded_test += 1
            else:
                raise ValueError(f"unexpected split: {r['split']}")
    gen4_rows.sort(key=lambda r: (r["split"], r["material_id"]))

    # Index Gen3 packed train+val shards
    gen3_receipt = json.loads((gen3_trainval_pack_dir / "PACKED_RECEIPT.json").read_text(encoding="utf-8"))
    gen3_index: dict[str, dict] = {}
    with (gen3_trainval_pack_dir / "index.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            gen3_index[q["parent_id"]] = q

    # Cache open Gen3 shard mmaps (LRU)
    gen3_shards: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def get_gen3_packed(q: dict) -> tuple[np.ndarray, np.ndarray]:
        s = int(q["shard"])
        pair = gen3_shards.pop(s, None)
        if pair is None:
            base = gen3_trainval_pack_dir / f"{s:04d}"
            pair = (
                np.load(base.with_suffix(".reflections.npy"), mmap_mode="r", allow_pickle=False),
                np.load(base.with_suffix(".metrics.npy"), mmap_mode="r", allow_pickle=False),
            )
        gen3_shards[s] = pair
        if len(gen3_shards) > 64:
            gen3_shards.popitem(last=False)
        arr, met = pair
        return arr[q["begin"] : q["stop"]], met[q["metric_row"]]

    def get_gen3_test_npz(mid: str, pid: str) -> tuple[np.ndarray, np.ndarray]:
        chk = gen3_test_cpu_cache_dir / "outputs" / mid / "checked.json"
        if not chk.is_file():
            raise FileNotFoundError(f"missing verified native reflection for {mid} ({pid})")
        meta = json.loads(chk.read_text(encoding="utf-8"))
        if meta["parent_id"] != pid or meta["material_id"] != mid:
            raise ValueError(f"identity conflict in test reflection cache for {mid}")
        npz_path = chk.with_name("reflections.npz")
        with np.load(npz_path, allow_pickle=False) as z:
            n = len(z["d"])
            out = np.empty(n, dtype=REFLECTION_DTYPE)
            out["hkl"] = z["hkl"]
            out["mult"] = z["multiplicity"]
            out["d"] = z["d"]
            out["fsq"] = z["fsq"]
            G = np.asarray(z["reciprocal_metric"], dtype="<f8")
        return out, G

    dest_dir.mkdir(parents=True)
    shard_receipts: list[dict] = []
    group: list[tuple[dict, np.ndarray, np.ndarray]] = []
    current_refl = 0
    counts = Counter()
    source_origin = Counter()
    index_path = dest_dir / "index.jsonl"

    with index_path.open("w", encoding="utf-8", newline="\n") as ind:
        def flush() -> None:
            if not group:
                return
            s = len(shard_receipts)
            prefix = f"{s:04d}"
            r_path = dest_dir / f"{prefix}.reflections.npy"
            m_path = dest_dir / f"{prefix}.metrics.npy"
            total_n = sum(len(a) for _, a, _ in group)
            ar = np.lib.format.open_memmap(r_path, mode="w+", dtype=REFLECTION_DTYPE, shape=(total_n,))
            gm = np.lib.format.open_memmap(m_path, mode="w+", dtype="<f8", shape=(len(group), 3, 3))
            off = 0
            for i, (r, refl_arr, G) in enumerate(group):
                n = len(refl_arr)
                ar[off : off + n] = refl_arr
                gm[i] = G
                ind.write(
                    json.dumps(
                        {
                            "material_id": r["material_id"],
                            "parent_id": r["parent_id"],
                            "split": r["split"],
                            "label_cs": r["label_cs"],
                            "label_sg": r["label_sg"],
                            "spacegroup_number": r["spacegroup_number"],
                            "class_name": r["crystal_system"],
                            "lattice_params": r["lattice_params"],
                            "shard": s,
                            "begin": off,
                            "stop": off + n,
                            "metric_row": i,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                off += n
            ar.flush()
            gm.flush()
            del ar, gm
            shard_receipts.append(
                {
                    "shard": s,
                    "n": len(group),
                    "reflection_count": off,
                    "arrays": {
                        p.name: {"bytes": p.stat().st_size, "sha256": file_sha256(p)} for p in (r_path, m_path)
                    },
                }
            )

        for r in gen4_rows:
            pid = r["parent_id"]
            if pid in gen3_index:
                refl_arr, G = get_gen3_packed(gen3_index[pid])
                # Copy into contiguous ndarray so shard LRU eviction cannot invalidate buffer before flush
                refl_arr = np.array(refl_arr, copy=True)
                G = np.array(G, copy=True)
                source_origin["gen3_trainval_pack"] += 1
            else:
                refl_arr, G = get_gen3_test_npz(r["material_id"], pid)
                source_origin["gen3_test_native_cache"] += 1

            n = len(refl_arr)
            if n < 1 or n > MAX_SHARD_REFLECTIONS:
                raise ValueError(f"invalid reflection count {n} for {r['material_id']}")
            if current_refl + n > MAX_SHARD_REFLECTIONS:
                flush()
                group = []
                current_refl = 0
            group.append((r, refl_arr, G))
            current_refl += n
            counts[r["split"]] += 1
        flush()

    summary = {
        "format": "gen4-native-reflection-mmap-v1",
        "scope": ["train", "validation"],
        "excluded_gen4_test_parents": excluded_test,
        "counts": dict(counts),
        "reflection_origins": dict(source_origin),
        "gen4_manifest_sha256": file_sha256(gen4_manifest_path),
        "gen3_source_pack_index_hash": gen3_receipt["index_hash"],
        "index_hash": file_sha256(index_path),
        "shards": shard_receipts,
    }
    (dest_dir / "PACKED_RECEIPT.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


class Gen4CachedStore:
    """Memory-mapped reader for ``gen4-native-reflection-mmap-v1`` returning Gen4Row items."""

    def __init__(self, root: str | Path, *, verify_shards: bool = False) -> None:
        self.root = Path(root)
        receipt_path = self.root / "PACKED_RECEIPT.json"
        self.receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if self.receipt.get("format") != "gen4-native-reflection-mmap-v1":
            raise ValueError("unexpected Gen4 packed cache format")
        index_path = self.root / "index.jsonl"
        if file_sha256(index_path) != self.receipt["index_hash"]:
            raise ValueError("Gen4 reflection index checksum mismatch")
        self.index_hash: str = str(self.receipt["index_hash"])

        self.rows: dict[str, list[dict]] = {"train": [], "validation": []}
        with index_path.open("r", encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                if x["split"] not in self.rows:
                    raise ValueError(f"unexpected split in train/val cache: {x['split']}")
                self.rows[x["split"]].append(x)

        for sp, ls in self.rows.items():
            ls.sort(key=lambda r: r["material_id"])
            if len(ls) != self.receipt["counts"].get(sp, 0):
                raise ValueError(f"row count mismatch for split {sp}")

        self._shards: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._verified: set[int] = set()
        if verify_shards:
            self.prepare()

    def _open_shard(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        if idx not in self._verified:
            meta = self.receipt["shards"][idx]
            for fn, spec in meta["arrays"].items():
                p = self.root / fn
                if p.stat().st_size != spec["bytes"] or file_sha256(p) != spec["sha256"]:
                    raise ValueError(f"Gen4 shard integrity failure: {p}")
            self._verified.add(idx)
        pair = self._shards.pop(idx, None)
        if pair is None:
            base = self.root / f"{idx:04d}"
            pair = (
                np.load(base.with_suffix(".reflections.npy"), mmap_mode="r", allow_pickle=False),
                np.load(base.with_suffix(".metrics.npy"), mmap_mode="r", allow_pickle=False),
            )
        self._shards[idx] = pair
        if len(self._shards) > 160:
            self._shards.popitem(last=False)
        return pair

    def prepare(self) -> None:
        for i in range(len(self.receipt["shards"])):
            self._open_shard(i)

    def get(self, split: str, indices: Iterable[int]) -> list[Gen4Row]:
        if split not in self.rows:
            raise ValueError(f"split {split!r} not present in Gen4 train/val store")
        out: list[Gen4Row] = []
        bucket = self.rows[split]
        for idx in indices:
            r = bucket[int(idx)]
            refl, met = self._open_shard(int(r["shard"]))
            out.append(
                Gen4Row(
                    material_id=r["material_id"],
                    parent_id=r["parent_id"],
                    label_cs=int(r["label_cs"]),
                    label_sg=int(r["label_sg"]),
                    lattice_params=np.asarray(r["lattice_params"], dtype=np.float32),
                    split=split,
                    reflections=refl[r["begin"] : r["stop"]],
                    metric=met[r["metric_row"]],
                )
            )
        return out
