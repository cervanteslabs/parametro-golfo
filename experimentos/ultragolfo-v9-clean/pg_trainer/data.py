"""Training data for Parámetro golfo: the published rows, in the published order.

Each parquet row is 1,001 tokens of one of 16 streams (lang x web/wiki x tier); block `pos` of a stream is
buf[pos*1000 : pos*1000 + 1001], so block pos+1 starts with the last token of block pos.
`datos/work/plan_ids.npy` / `plan_pos.npy` give (stream, pos) for every global row (from build.py `block_plan`).

Modes (the rows of step t are rows[t*B:(t+1)*B] in every mode; `get_batch_rows(start, end)` takes any
contiguous row range, e.g. for a batch-size ramp):
- exact: x = rows[:, :-1], y = rows[:, 1:] (T = 1000), identical to baseline/train.py.
- batch_stitch: inside the step's B rows, consecutive blocks of the same stream are joined (prev[:-1] + next)
  into runs of up to k = T // 1000 blocks; runs are packed into B // k slots of exactly T tokens, splitting a
  leftover run at block boundaries when it does not fit. Every target token of the B rows is predicted exactly
  once (checked on every batch). `run_id` marks the pieces of a slot; attention and RoPE positions reset at
  each piece (see `compute_doc_mask_ids`).

With `load_meta=True` every batch also carries `target_row` [S, T] (global row of each target token) and
`stratum` [S, T] (int64 lang * 2 + source, see STRATA), for per-stratum loss weighting.

Multi-epoch (`max_distinct_rows` = R > 0, exact mode only): only the first n_distinct = min(max_rows, R) rows are read
from disk, and run row r is dataset row r % n_distinct (sequential wrap-around, no shuffling); target_row holds the
dataset row. R = 0 loads max_rows rows as before.
"""
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ROW_LEN = 1001
BLOCK = ROW_LEN - 1
ROWS_PER_SHARD = 500_000
LANGS = ("es", "ca", "gl", "eu")
SOURCES = ("web", "wiki")
STRATA = tuple(f"{lang}_{src}" for lang in LANGS for src in SOURCES)  # id = lang * 2 + source
ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "datos" / "hf" / "data"
PLAN_DIR = ROOT / "datos" / "work"


def compute_doc_mask_ids(x: torch.Tensor, eos_id: int = 1, run_id: torch.Tensor | None = None):
    """Segment ids and per-segment RoPE positions for x [B, T].

    `<eos>` opens the next document at position 0 (segment_id = (x == eos).cumsum(-1)), which matches the
    lm-eval rolling windows with prefix_token_id = 1. If `run_id` is given, a change of run also opens a segment.
    Returns (segment_id int32 [B, T], position_ids int64 [B, T]).
    """
    boundary = x == eos_id
    if run_id is not None:
        change = torch.zeros_like(boundary)
        change[:, 1:] = run_id[:, 1:] != run_id[:, :-1]
        boundary = boundary | change
    segment_id = boundary.to(torch.int32).cumsum(-1, dtype=torch.int32)
    return segment_id, _positions_from_boundary(boundary)


def compute_run_ids(run_id: torch.Tensor):
    """Segments and positions from run boundaries only (packed pieces, no document masking)."""
    boundary = torch.zeros_like(run_id, dtype=torch.bool)
    boundary[:, 1:] = run_id[:, 1:] != run_id[:, :-1]
    return boundary.to(torch.int32).cumsum(-1, dtype=torch.int32), _positions_from_boundary(boundary)


def _positions_from_boundary(boundary: torch.Tensor) -> torch.Tensor:
    idx = torch.arange(boundary.shape[-1], device=boundary.device).expand_as(boundary)
    start = torch.where(boundary, idx, torch.zeros_like(idx)).cummax(-1).values
    return idx - start


class ParquetStreamLoader:
    """Loads the first `max_rows` training rows into RAM as a torch.uint16 tensor [N, 1001].

    Also keeps `lang` (0=es, 1=ca, 2=gl, 3=eu) and `source` (0=web, 1=wiki) ids per row.
    """

    def __init__(self, max_rows: int, mode: str = "exact", target_seq_len: int = BLOCK,
                 data_dir: Path = DATA_DIR, plan_dir: Path = PLAN_DIR, load_meta: bool = True, verify: bool = True,
                 max_distinct_rows: int = 0):
        assert mode in ("exact", "batch_stitch"), mode
        assert target_seq_len % BLOCK == 0, "target_seq_len must be a multiple of 1000"
        if mode == "exact":
            assert target_seq_len == BLOCK, "exact mode trains on T = 1000"
        self.mode, self.seq_len, self.k, self.verify = mode, target_seq_len, target_seq_len // BLOCK, verify
        self.n_rows, self.wrap = max_rows, max_distinct_rows > 0
        if self.wrap:  # multi-epoch: read only the distinct rows, wrap the run's rows around them
            assert mode == "exact", "max_distinct_rows (wrap-around) needs exact mode"
            max_rows = min(max_rows, max_distinct_rows)
        self.n_distinct = max_rows
        n_shards = -(-max_rows // ROWS_PER_SHARD)
        tokens = np.empty((max_rows, ROW_LEN), dtype=np.uint16)
        lang = np.empty(max_rows, dtype=np.int8) if load_meta else None
        source = np.empty(max_rows, dtype=np.int8) if load_meta else None
        filled = 0
        for i in range(n_shards):
            path = Path(data_dir) / f"train-{i:05d}-of-00004.parquet"
            take = min(ROWS_PER_SHARD, max_rows - filled)
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                if take <= 0:
                    break
                cols = ["tokens", "lang", "source"] if load_meta else ["tokens"]
                t = pf.read_row_group(rg, columns=cols)
                n = min(t.num_rows, take)
                t = t.slice(0, n)
                col = t.column("tokens").combine_chunks()
                tokens[filled:filled + n] = col.flatten().to_numpy().reshape(n, ROW_LEN)
                if load_meta:
                    lang[filled:filled + n] = _encode(t.column("lang"), LANGS)
                    source[filled:filled + n] = _encode(t.column("source"), SOURCES)
                filled += n
                take -= n
        assert filled == max_rows, f"only {filled} rows available, {max_rows} requested"
        self.np_tokens = tokens
        self.tokens = torch.from_numpy(tokens)  # torch.uint16 view, no copy
        self.lang = torch.from_numpy(lang) if load_meta else None
        self.source = torch.from_numpy(source) if load_meta else None
        self.stratum = (self.lang.long() * len(SOURCES) + self.source.long()) if load_meta else None
        self.plan_ids = self.plan_pos = None
        if mode == "batch_stitch":
            self.plan_ids = np.load(Path(plan_dir) / "plan_ids.npy", mmap_mode="r")[:max_rows].astype(np.int64)
            self.plan_pos = np.load(Path(plan_dir) / "plan_pos.npy", mmap_mode="r")[:max_rows].astype(np.int64)
            assert len(self.plan_ids) == max_rows

    def __len__(self) -> int:
        return self.n_rows

    def row_index(self, start: int, end: int) -> np.ndarray:
        """Dataset rows of run rows [start, end): np.arange(start, end) % n_distinct (wrap-around)."""
        return np.arange(start, end) % self.n_distinct

    def rows(self, start: int, end: int) -> torch.Tensor:
        assert 0 <= start < end <= len(self), (start, end, len(self))
        if self.wrap and end > self.n_distinct:
            return torch.from_numpy(self.np_tokens[self.row_index(start, end)].astype(np.int64))
        return torch.from_numpy(self.np_tokens[start:end].astype(np.int64))

    def get_batch(self, step: int, batch_rows: int) -> dict:
        """Batch for optimizer step `step`: rows [step*B, (step+1)*B)."""
        return self.get_batch_rows(step * batch_rows, (step + 1) * batch_rows)

    def get_batch_rows(self, start: int, end: int) -> dict:
        """Batch of the contiguous rows [start, end)."""
        if self.mode == "exact":
            rows = self.rows(start, end)
            batch = {"x": rows[:, :-1], "y": rows[:, 1:], "run_id": None, "n_targets": rows.shape[0] * BLOCK,
                     "n_pieces": rows.shape[0]}
            if self.stratum is not None and self.wrap:
                batch["target_row"] = torch.from_numpy(self.row_index(start, end)).unsqueeze(1).expand(-1, BLOCK)
            elif self.stratum is not None:
                batch["target_row"] = torch.arange(start, end).unsqueeze(1).expand(-1, BLOCK)
        else:
            batch = self.stitch(start, end)
        if self.stratum is not None:
            batch["stratum"] = self.stratum[batch["target_row"]]
        return batch

    # ------------------------------------------------------------------ batch_stitch

    def plan_runs(self, start: int, end: int) -> list[list[int]]:
        """Maximal runs (lists of global row indices) of consecutive blocks of one stream, inside [start, end)."""
        idx = np.arange(start, end)
        sid, pos = self.plan_ids[start:end], self.plan_pos[start:end]
        order = np.lexsort((pos, sid))
        runs, cur = [], [int(idx[order[0]])]
        for a, b in pairwise(order):
            if sid[a] == sid[b] and pos[b] == pos[a] + 1:
                cur.append(int(idx[b]))
            else:
                runs.append(cur)
                cur = [int(idx[b])]
        runs.append(cur)
        for run in runs:
            for r0, r1 in pairwise(run):
                if self.np_tokens[r0, -1] != self.np_tokens[r1, 0]:
                    raise ValueError(f"rows {r0} and {r1} are consecutive in the plan but do not overlap")
        return runs

    def pack(self, runs: list[list[int]], n_rows: int) -> list[list[list[int]]]:
        """Pack runs into n_rows // k slots of exactly k blocks (full chunks first, then best fit with splits)."""
        k = self.k
        assert n_rows % k == 0, f"batch of {n_rows} rows is not a multiple of k={k}"
        slots, rest = [], []
        for run in runs:
            for i in range(0, len(run), k):
                piece = run[i:i + k]
                (slots.append([piece]) if len(piece) == k else rest.append(piece))
        open_slots = [[] for _ in range(n_rows // k - len(slots))]
        free = [k] * len(open_slots)
        rest.sort(key=lambda p: (-len(p), p[0]))
        while rest:
            piece = rest.pop(0)
            fits = [j for j in range(len(open_slots)) if free[j] >= len(piece)]
            if fits:
                j = min(fits, key=lambda j: (free[j], j))
                open_slots[j].append(piece)
                free[j] -= len(piece)
                continue
            j = max(range(len(open_slots)), key=lambda j: (free[j], -j))
            assert free[j] > 0, "packing ran out of space"
            head, tail = piece[:free[j]], piece[free[j]:]
            open_slots[j].append(head)
            free[j] = 0
            rest.append(tail)
            rest.sort(key=lambda p: (-len(p), p[0]))
        assert all(f == 0 for f in free)
        return slots + open_slots

    def stitch(self, start: int, end: int) -> dict:
        n_rows = end - start
        slots = self.pack(self.plan_runs(start, end), n_rows)
        T = self.seq_len
        x = torch.empty(len(slots), T, dtype=torch.int64)
        y = torch.empty(len(slots), T, dtype=torch.int64)
        run_id = torch.empty(len(slots), T, dtype=torch.int32)
        target_row = torch.empty(len(slots), T, dtype=torch.int64) if self.stratum is not None else None
        n_pieces = 0
        for s, pieces in enumerate(slots):
            off = 0
            for p, piece in enumerate(pieces):
                rows = self.np_tokens[piece]
                seq = np.concatenate([rows[0]] + [r[1:] for r in rows[1:]]).astype(np.int64)
                n = len(seq) - 1
                x[s, off:off + n] = torch.from_numpy(seq[:-1])
                y[s, off:off + n] = torch.from_numpy(seq[1:])
                run_id[s, off:off + n] = p
                if target_row is not None:  # targets of piece row j are seq[j*1000 + 1 : (j+1)*1000 + 1]
                    target_row[s, off:off + n] = torch.tensor(piece).repeat_interleave(BLOCK)
                off += n
            assert off == T
            n_pieces += len(pieces)
        if self.verify:
            self._check_exactly_once(slots, start, end, y)
        single = all(len(p) == 1 for p in slots)
        batch = {"x": x, "y": y, "run_id": None if single else run_id, "n_targets": n_rows * BLOCK,
                 "n_pieces": n_pieces}
        if target_row is not None:
            batch["target_row"] = target_row
        return batch

    def _check_exactly_once(self, slots, start: int, end: int, y: torch.Tensor) -> None:
        """Every row of [start, end) appears once and y is exactly the concatenation of the rows' 1000 targets."""
        flat = [r for pieces in slots for piece in pieces for r in piece]
        assert sorted(flat) == list(range(start, end)), "stitched batch drops or duplicates rows"
        expected = np.concatenate([self.np_tokens[r, 1:] for r in flat]).astype(np.int64)
        assert y.numel() == (end - start) * BLOCK == expected.size, "target token count changed"
        assert np.array_equal(y.reshape(-1).numpy(), expected), "stitched targets differ from the rows' targets"


def _encode(col, vocab) -> np.ndarray:
    values = np.asarray(col.to_numpy(zero_copy_only=False))
    out = np.full(len(values), -1, dtype=np.int8)
    for i, v in enumerate(vocab):
        out[values == v] = i
    assert (out >= 0).all(), f"unexpected values in {set(values.tolist()) - set(vocab)}"
    return out
