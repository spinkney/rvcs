"""Deterministic BitTable (.cpkbin) reader and NativeSchema compiler.

Produces the exact same native mixed-type attribute schema and 64-bit schema_hash
as cellpack/src/native_schema.rs so Python MLX training and Rust inference stay
bit-for-bit aligned.
"""

from __future__ import annotations

import json
import re
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

CPKBIN_MAGIC = b"CPKBIN01"
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211


def _fnv1a_update(h: int, data: bytes) -> int:
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def _fnv1a_u64(h: int, val: int) -> int:
    return _fnv1a_update(h, struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF))


def _fnv1a_str(h: int, s: str) -> int:
    b = s.encode("utf-8")
    h = _fnv1a_u64(h, len(b))
    return _fnv1a_update(h, b)


@dataclass
class TargetColDomain:
    """Exact subset of [0, 1] (plus negative/zero flags) represented by one BitTable column."""
    col_id: int
    allow_neg: bool
    allow_zero: bool
    # List of (lo, hi) half-open intervals in normalized (0, 1], with hi > 1.0 meaning includes cap 1.0
    intervals: List[Tuple[float, float]]

    def to_dict(self) -> dict:
        return {
            "col_id": self.col_id,
            "allow_neg": self.allow_neg,
            "allow_zero": self.allow_zero,
            "intervals": [[lo, hi] for lo, hi in self.intervals],
        }


@dataclass
class NativeAttribute:
    attr_id: int
    name: str
    subset_id: int
    # "categorical", "refined_interval", or "continuous_target"
    kind: str
    col_ids: List[int]
    # For categorical / refined_interval:
    num_classes: int = 0
    has_other: bool = False
    value_labels: List[str] = field(default_factory=list)
    # For refined_interval: state s activates bit i (col_ids[i]) iff ((state_bitmasks[s] >> i) & 1) != 0
    state_bitmasks: List[int] = field(default_factory=list)
    # For continuous_target:
    target_idx: Optional[int] = None
    max_val: float = 1.0
    has_neg_col: Optional[int] = None
    has_na_col: Optional[int] = None
    col_domains: List[TargetColDomain] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "attr_id": self.attr_id,
            "name": self.name,
            "subset_id": self.subset_id,
            "kind": self.kind,
            "col_ids": self.col_ids,
            "num_classes": self.num_classes,
            "has_other": self.has_other,
            "value_labels": self.value_labels,
            "state_bitmasks": self.state_bitmasks,
            "target_idx": self.target_idx,
            "max_val": self.max_val,
            "has_neg_col": self.has_neg_col,
            "has_na_col": self.has_na_col,
            "col_domains": [d.to_dict() for d in self.col_domains],
        }


@dataclass
class NativeSchema:
    dataset_name: str
    num_rows: int
    num_cols: int
    num_targets: int
    attributes: List[NativeAttribute]
    cat_attr_indices: List[int]
    cont_attr_indices: List[int]
    total_cat_classes: int
    schema_hash: int

    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "num_targets": self.num_targets,
            "attributes": [a.to_dict() for a in self.attributes],
            "cat_attr_indices": self.cat_attr_indices,
            "cont_attr_indices": self.cont_attr_indices,
            "total_cat_classes": self.total_cat_classes,
            "schema_hash": self.schema_hash,
        }


@dataclass
class NativeDataset:
    schema: NativeSchema
    # Compact row matrices:
    # cat_states: uint16 [N, num_cat_attrs]
    cat_states: np.ndarray
    # cont_values: float32 [N, num_cont_attrs] in [0, 1]
    cont_values: np.ndarray
    # cont_hurdle_class: uint8 [N, num_cont_attrs]: 0 = zero/NA, 1 = positive (y > 0), 2 = neg (raw < 0)
    cont_hurdle_class: np.ndarray
    # Global empirical column means [C] and target means [T]
    global_col_means: np.ndarray
    global_target_means: np.ndarray
    # Per-category empirical class frequencies (flattened [total_cat_classes]) for set-predicate token pooling
    cat_class_priors: np.ndarray


def _parse_numeric_raw_value(
    raw_val: str,
    max_val: float,
    has_na_col: bool,
    has_neg_col: bool,
) -> Optional[Tuple[bool, bool, List[Tuple[float, float]]]]:
    """Parse a PUMS column raw_value into (allow_neg, allow_zero, intervals_in_0_1)."""
    if raw_val == "NA":
        return (False, True, [])
    m_lt = re.fullmatch(r"lt_(-?\d+(?:\.\d+)?)", raw_val)
    if m_lt:
        hi = float(m_lt.group(1))
        if hi <= 0.0:
            return (True, False, [])
        # Covers (0, hi/max_val); also covers zero iff there is no separate NA col and no separate lt_0 col
        allow_zero = (not has_na_col) and (not has_neg_col)
        return (not has_neg_col and not has_na_col, allow_zero, [(0.0, hi / max_val)])
    m_to = re.fullmatch(r"(-?\d+(?:\.\d+)?)_to_(-?\d+(?:\.\d+)?)", raw_val)
    if m_to:
        lo = float(m_to.group(1))
        hi = float(m_to.group(2))
        if lo <= 0.0 and hi > 0.0:
            return (False, not has_na_col, [(0.0, hi / max_val)])
        return (False, False, [(max(0.0, lo) / max_val, hi / max_val)])
    m_ge = re.fullmatch(r"(?:ge_|>=)(-?\d+(?:\.\d+)?)", raw_val)
    if m_ge:
        lo = float(m_ge.group(1))
        return (False, lo <= 0.0 and not has_na_col, [(max(0.0, lo) / max_val, 2.0)])
    return None


def compute_schema_hash(
    num_cols: int,
    num_targets: int,
    attributes: List[NativeAttribute],
) -> int:
    h = FNV_OFFSET
    h = _fnv1a_u64(h, num_cols)
    h = _fnv1a_u64(h, num_targets)
    h = _fnv1a_u64(h, len(attributes))
    for a in attributes:
        h = _fnv1a_u64(h, a.attr_id)
        h = _fnv1a_str(h, a.name)
        h = _fnv1a_str(h, a.kind)
        h = _fnv1a_u64(h, len(a.col_ids))
        for c in a.col_ids:
            h = _fnv1a_u64(h, c)
        h = _fnv1a_u64(h, a.num_classes)
        h = _fnv1a_u64(h, 1 if a.has_other else 0)
        h = _fnv1a_u64(h, len(a.state_bitmasks))
        for bm in a.state_bitmasks:
            h = _fnv1a_u64(h, bm)
        h = _fnv1a_u64(h, a.target_idx if a.target_idx is not None else 0xFFFFFFFF)
    return h


def load_cpkbin_as_native(
    path: str | Path,
    max_rows: Optional[int] = None,
) -> NativeDataset:
    """Load a cellpack .cpkbin file and compile it into a verified NativeDataset."""
    path = Path(path)
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != CPKBIN_MAGIC:
            raise ValueError(f"Invalid .cpkbin magic {magic!r} in {path}")
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))

        n_full = int(hdr["num_rows"])
        c = int(hdr["num_cols"])
        wpr = int(hdr["words_per_row"])
        n = min(n_full, max_rows) if max_rows is not None else n_full

        words_bytes = n * wpr * 8
        words = np.frombuffer(f.read(words_bytes), dtype=np.uint64).reshape(n, wpr)

        # Seek past remaining bit words if max_rows < n_full
        f.seek(16 + hlen + n_full * wpr * 8)
        target_meta = hdr["target_meta"]
        targets_list: List[np.ndarray] = []
        for _ in target_meta:
            raw_t = np.frombuffer(f.read(n_full * 4), dtype=np.float32)
            targets_list.append(np.ascontiguousarray(raw_t[:n]))

    columns = hdr["columns"]
    # Group columns by raw_attribute in order of first appearance (deterministic!)
    attr_order: List[str] = []
    by_attr: Dict[str, List[dict]] = defaultdict(list)
    for col in columns:
        ra = col["raw_attribute"]
        if ra not in by_attr:
            attr_order.append(ra)
        by_attr[ra].append(col)

    # Match target_meta entries to raw_attribute names (e.g., "elep_norm" -> "ELEP")
    target_by_attr: Dict[str, int] = {}
    matched_targets: set[int] = set()
    for t_idx, tm in enumerate(target_meta):
        tname = tm["name"].upper()
        base = tname[:-5] if tname.endswith("_NORM") else tname
        if base in by_attr:
            cols = by_attr[base]
            has_na = any(col["raw_value"] == "NA" for col in cols)
            has_neg = any(col["raw_value"] == "lt_0" for col in cols)
            all_ok = all(
                _parse_numeric_raw_value(col["raw_value"], float(tm["max_val"]), has_na, has_neg)
                is not None
                for col in cols
            )
            if all_ok:
                target_by_attr[base] = t_idx
                matched_targets.add(t_idx)

    # Compute exact global column means
    global_col_means = np.zeros(c, dtype=np.float32)
    for col_id in range(c):
        wi = col_id >> 6
        bit = np.uint64(1 << (col_id & 63))
        global_col_means[col_id] = float(np.count_nonzero(words[:, wi] & bit)) / max(n, 1)

    attributes: List[NativeAttribute] = []
    cat_attr_indices: List[int] = []
    cont_attr_indices: List[int] = []
    cat_state_cols: List[np.ndarray] = []
    cat_priors_list: List[np.ndarray] = []

    cont_vals_list: List[np.ndarray] = []
    cont_hurdle_list: List[np.ndarray] = []
    global_target_means = np.array(
        [float(t.mean()) for t in targets_list], dtype=np.float32
    )

    for ra in attr_order:
        cols = by_attr[ra]
        col_ids = [int(col["id"]) for col in cols]
        subset_id = int(cols[0]["subset_id"])

        if ra in target_by_attr:
            t_idx = target_by_attr[ra]
            tm = target_meta[t_idx]
            max_val = float(tm["max_val"])
            has_na_col = next((int(col["id"]) for col in cols if col["raw_value"] == "NA"), None)
            has_neg_col = next((int(col["id"]) for col in cols if col["raw_value"] == "lt_0"), None)
            domains: List[TargetColDomain] = []
            for col in cols:
                parsed = _parse_numeric_raw_value(
                    col["raw_value"], max_val, has_na_col is not None, has_neg_col is not None
                )
                assert parsed is not None
                domains.append(
                    TargetColDomain(
                        col_id=int(col["id"]),
                        allow_neg=parsed[0],
                        allow_zero=parsed[1],
                        intervals=parsed[2],
                    )
                )
            attr_id = len(attributes)
            attributes.append(
                NativeAttribute(
                    attr_id=attr_id,
                    name=ra,
                    subset_id=subset_id,
                    kind="continuous_target",
                    col_ids=col_ids,
                    target_idx=t_idx,
                    max_val=max_val,
                    has_neg_col=has_neg_col,
                    has_na_col=has_na_col,
                    col_domains=domains,
                )
            )
            cont_attr_indices.append(attr_id)
            y = targets_list[t_idx]
            cont_vals_list.append(y)
            # Determine exact hurdle class: 0 = zero/NA, 1 = positive (y > 0), 2 = neg (lt_0 bit set)
            h_cls = np.where(y > 0.0, 1, 0).astype(np.uint8)
            if has_neg_col is not None:
                neg_bits = ((words[:, has_neg_col >> 6] >> np.uint64(has_neg_col & 63)) & np.uint64(1)) != 0
                h_cls = np.where(neg_bits, 2, h_cls).astype(np.uint8)
            cont_hurdle_list.append(h_cls)
            continue

        # Check if this attribute has explicit >= threshold columns (non-target refined interval)
        has_ge = any(col["raw_value"].startswith(">=") for col in cols)
        if has_ge:
            assert len(cols) <= 63, f"RefinedInterval attribute {ra} has > 63 columns"
            pat = np.zeros(n, dtype=np.uint64)
            for bit_pos, cid in enumerate(col_ids):
                bits = (words[:, cid >> 6] >> np.uint64(cid & 63)) & np.uint64(1)
                pat |= bits << np.uint64(bit_pos)
            uniq_masks, inv_idx, counts = np.unique(pat, return_inverse=True, return_counts=True)
            state_bitmasks = [int(m) for m in uniq_masks.tolist()]
            labels = []
            for m in state_bitmasks:
                active = [cols[i]["raw_value"] for i in range(len(cols)) if (m >> i) & 1]
                labels.append("&".join(active) if active else "__OTHER__")
            attr_id = len(attributes)
            attributes.append(
                NativeAttribute(
                    attr_id=attr_id,
                    name=ra,
                    subset_id=subset_id,
                    kind="refined_interval",
                    col_ids=col_ids,
                    num_classes=len(state_bitmasks),
                    has_other=(0 in state_bitmasks),
                    value_labels=labels,
                    state_bitmasks=state_bitmasks,
                )
            )
            cat_attr_indices.append(attr_id)
            cat_state_cols.append(inv_idx.astype(np.uint16))
            cat_priors_list.append((counts.astype(np.float32) / max(n, 1)))
        else:
            # Pure mutually exclusive categorical (with optional __OTHER__ if any row has 0 active bits)
            k_cols = len(col_ids)
            state = np.full(n, k_cols, dtype=np.uint16)
            hit_sum = np.zeros(n, dtype=np.uint8)
            for idx_local, cid in enumerate(col_ids):
                mask = ((words[:, cid >> 6] >> np.uint64(cid & 63)) & np.uint64(1)) != 0
                hit_sum += mask.astype(np.uint8)
                state = np.where(mask, np.uint16(idx_local), state)
            if int(hit_sum.max()) > 1:
                # Fallback for non-mutex synthetic attribute groups: treat as refined_interval if <= 63 cols
                assert k_cols <= 63, f"Non-mutex attribute {ra} has {k_cols} > 63 cols"
                pat = np.zeros(n, dtype=np.uint64)
                for bit_pos, cid in enumerate(col_ids):
                    bits = (words[:, cid >> 6] >> np.uint64(cid & 63)) & np.uint64(1)
                    pat |= bits << np.uint64(bit_pos)
                uniq_masks, inv_idx, counts = np.unique(pat, return_inverse=True, return_counts=True)
                state_bitmasks = [int(m) for m in uniq_masks.tolist()]
                labels = [
                    "&".join(cols[i]["raw_value"] for i in range(k_cols) if (m >> i) & 1) or "__OTHER__"
                    for m in state_bitmasks
                ]
                attr_id = len(attributes)
                attributes.append(
                    NativeAttribute(
                        attr_id=attr_id,
                        name=ra,
                        subset_id=subset_id,
                        kind="refined_interval",
                        col_ids=col_ids,
                        num_classes=len(state_bitmasks),
                        has_other=(0 in state_bitmasks),
                        value_labels=labels,
                        state_bitmasks=state_bitmasks,
                    )
                )
                cat_attr_indices.append(attr_id)
                cat_state_cols.append(inv_idx.astype(np.uint16))
                cat_priors_list.append((counts.astype(np.float32) / max(n, 1)))
            else:
                has_other = bool(np.any(hit_sum == 0))
                num_classes = k_cols + (1 if has_other else 0)
                labels = [str(col["raw_value"]) for col in cols]
                if has_other:
                    labels.append("__OTHER__")
                counts = np.bincount(state, minlength=num_classes).astype(np.float32)
                attr_id = len(attributes)
                attributes.append(
                    NativeAttribute(
                        attr_id=attr_id,
                        name=ra,
                        subset_id=subset_id,
                        kind="categorical",
                        col_ids=col_ids,
                        num_classes=num_classes,
                        has_other=has_other,
                        value_labels=labels,
                    )
                )
                cat_attr_indices.append(attr_id)
                cat_state_cols.append(state)
                cat_priors_list.append(counts / max(n, 1))

    # Append any standalone continuous targets that did not match a BitTable raw_attribute
    for t_idx, tm in enumerate(target_meta):
        if t_idx in matched_targets:
            continue
        attr_id = len(attributes)
        attributes.append(
            NativeAttribute(
                attr_id=attr_id,
                name=str(tm["name"]),
                subset_id=len(hdr["subsets"]),
                kind="continuous_target",
                col_ids=[],
                target_idx=t_idx,
                max_val=float(tm["max_val"]),
            )
        )
        cont_attr_indices.append(attr_id)
        y = targets_list[t_idx]
        cont_vals_list.append(y)
        cont_hurdle_list.append(np.where(y > 0.0, 1, 0).astype(np.uint8))

    total_cat_classes = sum(attributes[i].num_classes for i in cat_attr_indices)
    schema_hash = compute_schema_hash(c, len(target_meta), attributes)

    schema = NativeSchema(
        dataset_name=str(hdr["name"]),
        num_rows=n,
        num_cols=c,
        num_targets=len(target_meta),
        attributes=attributes,
        cat_attr_indices=cat_attr_indices,
        cont_attr_indices=cont_attr_indices,
        total_cat_classes=total_cat_classes,
        schema_hash=schema_hash,
    )

    cat_states = (
        np.stack(cat_state_cols, axis=1).astype(np.uint16)
        if cat_state_cols
        else np.zeros((n, 0), dtype=np.uint16)
    )
    cont_values = (
        np.stack(cont_vals_list, axis=1).astype(np.float32)
        if cont_vals_list
        else np.zeros((n, 0), dtype=np.float32)
    )
    cont_hurdle_class = (
        np.stack(cont_hurdle_list, axis=1).astype(np.uint8)
        if cont_hurdle_list
        else np.zeros((n, 0), dtype=np.uint8)
    )
    cat_class_priors = (
        np.concatenate(cat_priors_list).astype(np.float32)
        if cat_priors_list
        else np.zeros(0, dtype=np.float32)
    )

    return NativeDataset(
        schema=schema,
        cat_states=cat_states,
        cont_values=cont_values,
        cont_hurdle_class=cont_hurdle_class,
        global_col_means=global_col_means,
        global_target_means=global_target_means,
        cat_class_priors=cat_class_priors,
    )
