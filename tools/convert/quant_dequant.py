"""Dequantizers for quant_legacy/quant_k/quant_tq/quant_iq (ggml-quants.c @ pin 3cf03257)."""
from __future__ import annotations

import numpy as np

from quant_common import F, _EPS, _blocks, _f16, _h2, _ni, _ni1
from quant_tables import (iq1s_grid, iq2s_grid, iq2xs_grid, iq2xxs_grid, iq3s_grid,
                          iq3xxs_grid, kgrid_1bit_2048, kgrid_2bit_1024, kgrid_2bit_256,
                          kgrid_2bit_512, kgrid_256, kgrid_512, ksigns_iq2xs,
                          kvalues_iq4nl)
from quant_iq import _iq2_data, _iq3_data

# ------------------------------------------------------------- dequants IQ ----
def _grid_of(kgrid):
    return _iq2_data(kgrid, 3)[0] if len(kgrid) <= 512 else _iq2_data(kgrid, 3)[0]


def dequant_iq2_xxs(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 66)
    _vals = np.array([8, 25, 43], np.float32)
    grid = np.array([[ _vals[(int(kgrid_2bit_256[k]) >> (2 * i)) & 3] for i in range(8)] for k in range(256)], np.float32)
    y = np.zeros((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        q2 = blk[2:66].view(np.uint32)
        for ib in range(8):
            scale = d * (F(0.5) + F(int(q2[2 * ib + 1]) >> 28)) * F(0.25)
            if scale == 0:
                continue
            for k in range(4):
                gi = (int(q2[2 * ib]) >> (8 * k)) & 0xFF
                signs = ksigns_iq2xs[(int(q2[2 * ib + 1]) >> (7 * k)) & 0x7F]
                for j in range(8):
                    y[bi, 32 * ib + 8 * k + j] = scale * grid[gi, j] * F(-1 if signs & (1 << j) else 1)
    return (y).reshape(-1)


def dequant_iq2_xs(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 74)
    grid = _iq2_data(kgrid_2bit_512, 3)[0]
    y = np.zeros((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        q2 = blk[2:66].view(np.uint16)
        for ib in range(16):
            scale = d * F(2 * (int(blk[66 + ib // 2]) >> (4 * (ib % 2)) & 0xF) + 1)
            if scale == 0:
                continue
            for k in range(2):
                gi = int(q2[2 * ib + k]) & 0x1FF
                signs = ksigns_iq2xs[int(q2[2 * ib + k]) >> 9]
                for j in range(8):
                    y[bi, 16 * ib + 8 * k + j] = scale * F(int(grid[gi, j])) * F(-1 if signs & (1 << j) else 1)
    return (y).reshape(-1)


def dequant_iq2_s(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 82)
    grid = _iq2_data(kgrid_2bit_1024, 1)[0]
    y = np.zeros((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        for ib in range(16):
            scale = d * F(2 * (int(blk[74 + ib // 2]) >> (4 * (ib % 2)) & 0xF) + 1)
            if scale == 0:
                continue
            for k in range(2):
                i8 = 2 * ib + k
                gi = int(blk[2 + i8]) | (((int(blk[66 + i8 // 4]) >> (2 * (i8 % 4))) & 3) << 8)
                signs = int(blk[34 + i8])
                for j in range(8):
                    y[bi, 16 * ib + 8 * k + j] = scale * F(int(grid[gi, j])) * F(-1 if signs & (1 << j) else 1)
    return (y).reshape(-1)


def dequant_iq3_xxs(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 98)
    grid = _iq3_data(kgrid_256, 3)[0]
    y = np.zeros((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        sas = blk[66:].view(np.uint32)
        for ib in range(8):
            aux = int(sas[ib])
            db = d * F(2 * (aux >> 28) + 1)
            for l in range(4):
                signs = ksigns_iq2xs[(aux >> (7 * l)) & 0x7F]
                g1, g2 = int(blk[2 + 8 * ib + 2 * l]), int(blk[2 + 8 * ib + 2 * l + 1])
                for j in range(4):
                    y[bi, 32 * ib + 8 * l + j] = db * F(int(grid[g1, j])) * F(-1 if signs & (1 << j) else 1)
                    y[bi, 32 * ib + 8 * l + 4 + j] = db * F(int(grid[g2, j])) * F(-1 if signs & (1 << (j + 4)) else 1)
    return (y).reshape(-1)


def dequant_iq3_s(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 110)
    grid = _iq3_data(kgrid_512, 3)[0]
    y = np.zeros((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        for ib in range(8):
            scale = d * F(2 * (int(blk[106 + ib // 2]) >> (4 * (ib % 2)) & 0xF) + 1)
            if scale == 0:
                continue
            for l in range(4):
                signs = int(blk[74 + 4 * ib + l])
                for k in (2 * l, 2 * l + 1):
                    gi = int(blk[2 + 8 * ib + k]) | (((int(blk[66 + ib]) >> k) & 1) << 8)
                    for j in range(4):
                        y[bi, 32 * ib + 4 * k + j] = scale * F(int(grid[gi, j])) * F(-1 if signs & (1 << (4 * (k % 2) + j)) else 1)
    return (y).reshape(-1)


def dequant_iq1_s(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 50)
    grid = np.asarray(iq1s_grid, np.uint64).view(np.int8).reshape(-1, 8)
    y = np.zeros((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        qh = blk[34:].view(np.uint16)
        for ib in range(8):
            dl = d * F(2 * ((int(qh[ib]) >> 12) & 7) + 1)
            delta = F(-0.125) if int(qh[ib]) & 0x8000 else F(0.125)
            for l in range(4):
                gi = int(blk[2 + 4 * ib + l]) | (((int(qh[ib]) >> (3 * l)) & 7) << 8)
                for j in range(8):
                    y[bi, 32 * ib + 8 * l + j] = dl * (F(int(grid[gi, j])) + delta)
    return (y).reshape(-1)


def dequant_iq1_m(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 56)
    grid = np.asarray(iq1s_grid, np.uint64).view(np.int8).reshape(-1, 8)
    y = np.zeros((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        sc = blk[48:].view(np.uint16)
        su16 = (int(sc[0]) >> 12) | ((int(sc[1]) >> 8) & 0x00F0) | ((int(sc[2]) >> 4) & 0x0F00) | (int(sc[3]) & 0xF000)
        d = np.float32(np.atleast_1d(np.array(su16, np.uint16)).view(np.float16)[0])
        qh = blk[32:48]
        for ib in range(8):
            dl1 = d * F(2 * ((int(sc[ib // 2]) >> (6 * (ib % 2))) & 7) + 1)
            dl2 = d * F(2 * ((int(sc[ib // 2]) >> (6 * (ib % 2) + 3)) & 7) + 1)
            idx = [int(blk[4 * ib + l]) | ((int(qh[2 * ib + l // 2]) << (8 if l % 2 == 0 else 4)) & 0x700) for l in range(4)]
            delta = [F(-0.125) if int(qh[2 * ib]) & 0x08 else F(0.125),
                     F(-0.125) if int(qh[2 * ib]) & 0x80 else F(0.125),
                     F(-0.125) if int(qh[2 * ib + 1]) & 0x08 else F(0.125),
                     F(-0.125) if int(qh[2 * ib + 1]) & 0x80 else F(0.125)]
            for l in range(2):
                for j in range(8):
                    y[bi, 32 * ib + 8 * l + j] = dl1 * (F(int(grid[idx[l], j])) + delta[l])
            for l in range(2, 4):
                for j in range(8):
                    y[bi, 32 * ib + 8 * l + j] = dl2 * (F(int(grid[idx[l], j])) + delta[l])
    return (y).reshape(-1)


