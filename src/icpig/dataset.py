"""Fast memory-mapped PyTorch dataset and causal window extraction for icpig."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from .schema import EXTRACRANIAL_IDX, IH_HORIZONS, IH_THRESHOLDS

ChannelMode = Literal["multivar", "univar", "extracranial", "all_hr"]


class ICPWindowDataset(Dataset):
    """Memory-resident multivariate ICP forecasting dataset with strict causal imputation & masks."""

    def __init__(
        self,
        store_dir: str | Path,
        split: str,
        ctx_len: int | None = None,
        hor_len: int | None = None,
        mode: ChannelMode = "multivar",
        max_windows: int | None = None,
        channel_dropout_p: float = 0.0,
        use_revin: bool = False,
        pure_revin: bool = False,
        source_filter: str | None = None,
        seed: int = 0,
    ):
        self.store_dir = Path(store_dir)
        self.split = split
        self.meta = json.loads((self.store_dir / "meta.json").read_text())
        self.ctx_len = int(ctx_len or self.meta["ctx_len"])
        self.hor_len = int(hor_len or self.meta["hor_len"])
        self.mode = mode
        self.use_revin = bool(use_revin)
        self.pure_revin = bool(pure_revin)
        self.channel_dropout_p = float(channel_dropout_p) if split == "train" else 0.0

        self.series = np.load(self.store_dir / "series.npy")  # load into RAM (~20-200 MB, instant!)
        self.offsets = np.load(self.store_dir / "offsets.npy")
        self.windows = np.load(self.store_dir / f"windows_{split}.npy")

        if source_filter:
            recs = self.meta.get("records", [])
            keep_r = {i for i, r in enumerate(recs) if source_filter in str(r.get("source", ""))}
            if keep_r:
                m_src = np.isin(self.windows[:, 0], list(keep_r))
                self.windows = self.windows[m_src]

        if max_windows is not None and len(self.windows) > max_windows:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(len(self.windows), max_windows, replace=False))
            self.windows = self.windows[idx]

        ch_mean = np.asarray(self.meta["ch_mean"], dtype=np.float32)
        ch_std = np.asarray(self.meta["ch_std"], dtype=np.float32)
        n_total_ch = self.series.shape[1]

        if mode == "multivar":
            self.ch_idx = np.arange(n_total_ch, dtype=np.int64)
        elif mode == "univar":
            # Only ICP and ICP-derived dynamics (0, 11, 12, 13 if 14ch store, else 0)
            self.ch_idx = np.array([0, 11, 12, 13], dtype=np.int64) if n_total_ch >= 14 else np.array([0], dtype=np.int64)
        elif mode == "extracranial":
            self.ch_idx = np.array([c for c in EXTRACRANIAL_IDX if c < n_total_ch], dtype=np.int64)
        elif mode == "all_hr":
            self.ch_idx = np.arange(n_total_ch, dtype=np.int64)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.n_ch = len(self.ch_idx)
        self.ch_mean = ch_mean[self.ch_idx]
        self.ch_std = ch_std[self.ch_idx]
        self.icp_mean = float(ch_mean[0])
        self.icp_std = float(ch_std[0])
        # Output feature channel count (2*n_ch when use_revin concatenates local asinh-RevIN + global; n_ch when pure_revin)
        self.out_ch = self.n_ch * 2 if (self.use_revin and not self.pure_revin) else self.n_ch

    def patient_sample_weights(self, power: float = 0.5) -> np.ndarray:
        """Inverse patient-frequency weights (1 / count^power) so long stays don't dominate training."""
        pids = self.windows[:, 2]
        uniq, inv, cnts = np.unique(pids, return_inverse=True, return_counts=True)
        w = 1.0 / np.power(cnts.astype(np.float64), power)
        return w[inv]

    def __len__(self) -> int:
        return len(self.windows)

    def _causal_ffill(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Causal forward-fill per channel; optional shift-invariant local RevIN+asinh features."""
        obs = np.isfinite(x)
        xn = (x - self.ch_mean[None, :]) / self.ch_std[None, :]
        L, C = xn.shape
        out_g = np.zeros_like(xn, dtype=np.float32)
        for c in range(C):
            last = 0.0
            col = xn[:, c]
            oc = obs[:, c]
            for t in range(L):
                if oc[t]:
                    last = float(col[t])
                out_g[t, c] = last

        if not self.use_revin and not self.pure_revin:
            return out_g, obs.astype(np.float32)

        # Shift-invariant causal local normalization + asinh squash (matches Timestral's domain-invariance!)
        out_loc = np.zeros_like(xn, dtype=np.float32)
        for c in range(C):
            oc = obs[:, c]
            if not oc.any():
                continue
            vals = x[oc, c]
            anchor = float(vals[-1])  # strictly causal: last observed value in context <= t_0
            loc_sd = max(float(np.std(vals)), float(self.ch_std[c]) * 0.25, 0.5)
            last_v = 0.0
            col_raw = x[:, c]
            for t in range(L):
                if oc[t]:
                    last_v = float(np.arcsinh((float(col_raw[t]) - anchor) / loc_sd))
                out_loc[t, c] = last_v

        if self.pure_revin:
            return out_loc, obs.astype(np.float32)

        out_all = np.concatenate([out_loc, np.arcsinh(out_g)], axis=-1).astype(np.float32)
        mask_all = np.concatenate([obs, obs], axis=-1).astype(np.float32)
        return out_all, mask_all

    def get_raw_window(self, idx: int) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Return raw physical (ctx [L, C_sel], y_true [H], last_icp, patient_id) with NaNs preserved."""
        r_idx, anc, pid = int(self.windows[idx, 0]), int(self.windows[idx, 1]), int(self.windows[idx, 2])
        off = int(self.offsets[r_idx])
        rec_end = int(self.offsets[r_idx + 1])
        c_start = anc - self.ctx_len
        if c_start >= 0:
            ctx = self.series[off + c_start : off + anc, :][:, self.ch_idx]
        else:
            pad = -c_start
            ctx = np.full((self.ctx_len, self.n_ch), np.nan, dtype=np.float32)
            ctx[pad:] = self.series[off : off + anc, :][:, self.ch_idx]
        y_end = min(rec_end, off + anc + self.hor_len)
        y_avail = self.series[off + anc : y_end, 0]
        if len(y_avail) == self.hor_len:
            y = y_avail
        else:
            y = np.full(self.hor_len, np.nan, dtype=np.float32)
            y[: len(y_avail)] = y_avail
        last_icp = float(self.series[off + anc - 1, 0])
        return ctx, y, last_icp, pid

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ctx, y, last_icp, pid = self.get_raw_window(idx)
        x_norm, x_mask = self._causal_ffill(ctx)

        # Optional modality/covariate dropout during training (never drop ICP channel 0 in multivar!)
        if self.channel_dropout_p > 0.0 and self.n_ch > 1:
            start_c = 1 if self.mode in ("multivar", "all_hr") else 0
            for c in range(start_c, self.n_ch):
                if np.random.random() < self.channel_dropout_p:
                    x_norm[:, c] = 0.0
                    x_mask[:, c] = 0.0
                    if self.use_revin and not self.pure_revin:
                        x_norm[:, c + self.n_ch] = 0.0
                        x_mask[:, c + self.n_ch] = 0.0

        # Anchor-relative ICP channel (extra stability when ICP is included!)
        y_ok = np.isfinite(y)
        y_clean = np.where(y_ok, y, last_icp).astype(np.float32)

        # Clinical IH labels [6]: (IH15 @ 15m, 30m, 60m; IH20 @ 15m, 30m, 60m)
        # Scale horizon indices appropriately for 10s store (hor_len=180 = 30m -> 5m, 15m, 30m)
        ih_y = np.zeros(6, dtype=np.float32)
        ih_m = np.zeros(6, dtype=np.float32)
        if self.hor_len == 60:
            h_list = IH_HORIZONS  # (15, 30, 60)
            k_min = (3, 5, 5)
        else:
            # 10s store (hor_len=180 = 30m): evaluate at 5m (30), 15m (90), 30m (180)
            h_list = (30, 90, min(180, self.hor_len))
            k_min = (6, 12, 18)

        pos = 0
        for thr in IH_THRESHOLDS:
            for h, km in zip(h_list, k_min):
                if h <= self.hor_len:
                    okw = y_ok[:h]
                    if okw.sum() >= max(3, h // 3):
                        ih_m[pos] = 1.0
                        ih_y[pos] = float(((y[:h] >= thr) & okw).sum() >= km)
                pos += 1

        return {
            "x": torch.from_numpy(x_norm),                               # [L, C]
            "mask": torch.from_numpy(x_mask),                            # [L, C]
            "last_icp": torch.tensor(last_icp, dtype=torch.float32),     # []
            "y": torch.from_numpy(y_clean),                              # [H]
            "y_mask": torch.from_numpy(y_ok.astype(np.float32)),         # [H]
            "ih_y": torch.from_numpy(ih_y),                              # [6]
            "ih_mask": torch.from_numpy(ih_m),                           # [6]
            "pid": torch.tensor(pid, dtype=torch.long),                  # []
        }
