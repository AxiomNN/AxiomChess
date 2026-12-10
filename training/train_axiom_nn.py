#!/usr/bin/env python3
"""
AxiomChess Neural Network Training & Distillation Script (PyTorch -> ONNX)
==========================================================================

Implements chess-adapted (112x8x8 -> policy[1858], wdl[3]) versions of the
7 selected Mq4NNOctober26 architectures:
  1. holotensor : NeuralNetworkHoloTensor (64-sq Transformer + Holographic side-channel)
  2. patchtst   : NeuralNetworkPatchTST (2D spatial patch Transformer)
  3. hhm        : Form12 Tensor / HHM (Pre-Norm Transformer + complex phase memory)
  4. tcn2d      : NeuralNetworkTCN transposed to 2D (dilated 2D residual conv + SE)
  5. gnn        : NeuralNetworkGNN (64-node chess graph with queen+knight edges)
  6. xlstm      : NeuralNetworkXLSTM (VSN plane gate + mLSTM-style 2D scan)
  7. rapid      : NeuralNetworkRAPID (multi-scale 2D + TCN2D + Top-2 MoE routing)

Supports:
  - Teacher distillation from any existing AxiomChess/LC0 .onnx or .pb/.pb.gz net
    (auto-converts .pb/.pb.gz via lc0.exe leela2onnx when available).
  - PGN dataset parsing & .npz shard caching (exact LC0 112-plane & 1858-move mapping).
  - Direct ONNX export compatible with AxiomChess OnnxNeuralBackend (CUDA / CPU).

Note on .pb/.pb.gz vs .onnx:
  LC0's .pb/.pb.gz protobuf schema only encodes standard ResNet/SE-ResNet or LC0
  Transformer layers and cannot represent GNN, xLSTM, RAPID, PatchTST, HHM, or
  HoloTensor. AxiomChess already ships ONNX Runtime CUDA in build/Release, so
  exporting to .onnx is the native, zero-friction path for custom architectures.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

LC0_INPUT_PLANES = 112
LC0_POLICY_SIZE = 1858
LC0_HISTORY_LEN = 8


# =============================================================================
# 1. EXACT AXIOMCHESS / LC0 ENCODING (Matches src/lc0_encoder.cpp)
# =============================================================================

def build_policy_lookup() -> Dict[Tuple[int, int, int], int]:
    """Builds (from_sq, to_sq, promo_idx) -> [0..1857] matching Lc0Encoder::init()."""
    lookup: Dict[Tuple[int, int, int], int] = {}
    idx = 0

    def is_queen_or_knight(f: int, t: int) -> bool:
        if f == t:
            return False
        fx, fy = f & 7, f >> 3
        tx, ty = t & 7, t >> 3
        dx, dy = abs(tx - fx), abs(ty - fy)
        return dx == 0 or dy == 0 or dx == dy or (dx == 1 and dy == 2) or (dx == 2 and dy == 1)

    for frm in range(64):
        for to in range(64):
            if is_queen_or_knight(frm, to):
                lookup[(frm, to, 0)] = idx
                idx += 1

    # Underpromotions from rank 7 (index 6) to rank 8 (index 7): N=1, B=2, R=3
    for f_file in range(8):
        frm = 6 * 8 + f_file
        for df in (-1, 0, 1):
            tf = f_file + df
            if 0 <= tf < 8:
                to = 7 * 8 + tf
                for p in (1, 2, 3):
                    lookup[(frm, to, p)] = idx
                    idx += 1

    assert idx == LC0_POLICY_SIZE, f"Expected {LC0_POLICY_SIZE}, got {idx}"
    return lookup


POLICY_LOOKUP = build_policy_lookup()


NO_TRANSFORM = 0
FLIP_TRANSFORM = 1
MIRROR_TRANSFORM = 2
TRANSPOSE_TRANSFORM = 4


def _orient_square_policy(sq: int, turn_is_white: bool, transform: int = 0) -> int:
    s = sq if turn_is_white else (sq ^ 56)
    if transform:
        f = s & 7
        r = s >> 3
        if (transform & (MIRROR_TRANSFORM | TRANSPOSE_TRANSFORM)) != 0:
            r ^= 7
        if (transform & (FLIP_TRANSFORM | TRANSPOSE_TRANSFORM)) != 0:
            f ^= 7
        s = (r << 3) | f
    return s


def _orient_square_plane(sq: int, turn_is_white: bool, transform: int = 0) -> int:
    s = sq if turn_is_white else (sq ^ 56)
    if transform:
        f = s & 7
        r = s >> 3
        if transform & FLIP_TRANSFORM:
            f ^= 7
        if transform & MIRROR_TRANSFORM:
            r ^= 7
        if transform & TRANSPOSE_TRANSFORM:
            f, r = 7 - r, 7 - f
        s = (r << 3) | f
    return s


def build_untransform_perms() -> Dict[int, np.ndarray]:
    """Permutations mapping transformed policy indices back to untransformed indices."""
    perms: Dict[int, np.ndarray] = {}
    for tr in range(8):
        perm = np.arange(LC0_POLICY_SIZE, dtype=np.int64)
        for (frm, to, promo), idx in POLICY_LOOKUP.items():
            tf = _orient_square_policy(frm, True, tr)
            tt = _orient_square_policy(to, True, tr)
            perm[idx] = POLICY_LOOKUP[(tf, tt, promo)]
        perms[tr] = perm
    return perms


UNTRANSFORM_PERMS = build_untransform_perms()


def _bb_reverse_bits_in_bytes(v: int) -> int:
    r = 0
    for i in range(8):
        b = (v >> (i * 8)) & 0xFF
        b = ((b & 0xF0) >> 4) | ((b & 0x0F) << 4)
        b = ((b & 0xCC) >> 2) | ((b & 0x33) << 2)
        b = ((b & 0xAA) >> 1) | ((b & 0x55) << 1)
        r |= b << (i * 8)
    return r


def _bb_reverse_bytes(v: int) -> int:
    r = 0
    for i in range(8):
        r |= ((v >> (i * 8)) & 0xFF) << ((7 - i) * 8)
    return r


def _bb_anti_diagonal_transpose(v: int) -> int:
    out = 0
    while v:
        lsb = v & -v
        sq = lsb.bit_length() - 1
        v ^= lsb
        f = sq & 7
        r = sq >> 3
        nsq = ((7 - f) << 3) | (7 - r)
        out |= 1 << nsq
    return out


def _apply_transform_bb(tr: int, v: int) -> int:
    if tr & FLIP_TRANSFORM:
        v = _bb_reverse_bits_in_bytes(v)
    if tr & MIRROR_TRANSFORM:
        v = _bb_reverse_bytes(v)
    if tr & TRANSPOSE_TRANSFORM:
        v = _bb_anti_diagonal_transpose(v)
    return v


def _orient_bb(bb: int, turn_is_white: bool) -> int:
    if turn_is_white:
        return bb
    out = 0
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        out |= 1 << (sq ^ 56)
    return out


def choose_transform(board, input_format: int) -> int:
    import chess

    tr = NO_TRANSFORM
    if input_format < 3 or board.castling_rights != 0:
        return tr

    us = board.turn
    ours = _orient_bb(int(board.occupied_co[us]), us)
    theirs = _orient_bb(int(board.occupied_co[not us]), us)
    all_bb = ours | theirs

    our_king = ours & _orient_bb(int(board.kings), us)
    if our_king & 0x0F0F0F0F0F0F0F0F:
        tr |= FLIP_TRANSFORM
        our_king = _bb_reverse_bits_in_bytes(our_king)

    if _orient_bb(int(board.pawns), us) != 0:
        return tr

    if our_king & 0xFFFFFFFF00000000:
        tr |= MIRROR_TRANSFORM
        our_king = _bb_reverse_bytes(our_king)

    if our_king & 0xE0C08000:
        tr |= TRANSPOSE_TRANSFORM
        return tr

    if our_king & 0x10204080:
        tests = (
            all_bb,
            ours,
            _orient_bb(int(board.kings), us),
            _orient_bb(int(board.queens), us),
            _orient_bb(int(board.rooks), us),
            _orient_bb(int(board.knights), us),
            _orient_bb(int(board.bishops), us),
        )
        for bb in tests:
            v = _apply_transform_bb(tr, bb)
            alt = _bb_anti_diagonal_transpose(v)
            if v < alt:
                return tr
            if v > alt:
                return tr | TRANSPOSE_TRANSFORM

    return tr


def move_to_policy_index(move, turn_is_white: bool, transform: int = 0) -> int:
    import chess  # python-chess

    frm = _orient_square_policy(move.from_square, turn_is_white, transform)
    to = _orient_square_policy(move.to_square, turn_is_white, transform)
    promo_idx = 0
    if move.promotion is not None:
        if move.promotion == chess.KNIGHT:
            promo_idx = 1
        elif move.promotion == chess.BISHOP:
            promo_idx = 2
        elif move.promotion == chess.ROOK:
            promo_idx = 3
    return POLICY_LOOKUP.get((frm, to, promo_idx), -1)


def encode_board_history(history_boards: List, input_format: int = 1) -> np.ndarray:
    """
    Encodes up to 8 boards (history_boards[-1] is current) into float32 [112, 8, 8],
    matching AxiomChess Lc0Encoder::encode_position().
    """
    import chess

    out = np.zeros((LC0_INPUT_PLANES, 64), dtype=np.float32)
    cur = history_boards[-1]
    us = cur.turn  # True=White, False=Black
    them = not us

    tr = choose_transform(cur, input_format)
    canonical = input_format >= 3
    skip_non_repeats = input_format in (5, 133)

    n_hist = len(history_boards)
    piece_types = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)

    # Track board keys for repetition plane
    keys = [b._transposition_key() for b in history_boards]

    written = 0
    for hidx in range(n_hist - 1, -1, -1):
        if written >= LC0_HISTORY_LEN:
            break
        hb = history_boards[hidx]
        is_current = (hidx == n_hist - 1)

        if canonical and not is_current and hb.castling_rights != cur.castling_rights:
            break
        if canonical and not is_current and hb.ep_square is not None:
            break

        cur_key = keys[hidx]
        repeated = any(keys[prev] == cur_key for prev in range(hidx))
        if skip_non_repeats and not is_current and not repeated:
            if hb.halfmove_clock == 0:
                break
            continue

        base = written * 13
        for p_idx, pt in enumerate(piece_types):
            for sq in hb.pieces(pt, us):
                out[base + p_idx, _orient_square_plane(sq, us, tr)] = 1.0
            for sq in hb.pieces(pt, them):
                out[base + 6 + p_idx, _orient_square_plane(sq, us, tr)] = 1.0

        if repeated:
            out[base + 12, :] = 1.0

        written += 1
        if canonical and hb.halfmove_clock == 0:
            break

    # Castling planes 104..107
    us_ooo = chess.BB_A1 if us == chess.WHITE else chess.BB_A8
    us_oo = chess.BB_H1 if us == chess.WHITE else chess.BB_H8
    th_ooo = chess.BB_A8 if us == chess.WHITE else chess.BB_A1
    th_oo = chess.BB_H8 if us == chess.WHITE else chess.BB_H1

    if input_format >= 2:
        if cur.castling_rights & us_ooo:
            out[104, _orient_square_plane(0, True, tr)] = 1.0
        if cur.castling_rights & us_oo:
            out[105, _orient_square_plane(7, True, tr)] = 1.0
        if cur.castling_rights & th_ooo:
            out[106, _orient_square_plane(56, True, tr)] = 1.0
        if cur.castling_rights & th_oo:
            out[107, _orient_square_plane(63, True, tr)] = 1.0
    else:
        if cur.castling_rights & us_ooo:
            out[104, :] = 1.0
        if cur.castling_rights & us_oo:
            out[105, :] = 1.0
        if cur.castling_rights & th_ooo:
            out[106, :] = 1.0
        if cur.castling_rights & th_oo:
            out[107, :] = 1.0

    if canonical:
        if cur.ep_square is not None:
            ep_mask = 0x0101010101010101 << (cur.ep_square & 7)
            if tr:
                ep_mask = _apply_transform_bb(tr, ep_mask)
            for sq in range(64):
                if (ep_mask >> sq) & 1:
                    out[108, sq] = 1.0
    else:
        if not us:
            out[108, :] = 1.0

    out[109, :] = float(cur.halfmove_clock) / 100.0 if input_format >= 4 else float(cur.halfmove_clock)
    if input_format in (132, 133) and not us:
        out[110, :] = 1.0
    out[111, :] = 1.0
    return out.reshape(LC0_INPUT_PLANES, 8, 8)


# =============================================================================
# 2. SHARED CHESS HEADS (Policy 1858 + WDL 3)
# =============================================================================

class AttentionPolicyHead(nn.Module):
    """
    LC0 T79-style Attention Policy Head:
    Computes pairwise (from_sq, to_sq) logits over the 64 squares plus
    rank-8 underpromotion offsets, mapping directly to the 1858 LC0 policy.
    """

    def __init__(self, channels: int, d_pol: int = 64):
        super().__init__()
        self.d_pol = d_pol
        self.emb_proj = nn.Linear(channels, d_pol)
        self.emb_norm = nn.LayerNorm(d_pol)
        self.wq = nn.Linear(d_pol, d_pol)
        self.wk = nn.Linear(d_pol, d_pol)
        self.ppo = nn.Linear(d_pol, 3)

        base_idx = [0] * 1792
        promo_base_idx = [0] * 66
        promo_ppo_idx = [0] * 66
        for (frm, to, promo), idx in POLICY_LOOKUP.items():
            if idx < 1792:
                base_idx[idx] = frm * 64 + to
            else:
                p_i = idx - 1792
                promo_base_idx[p_i] = frm * 64 + to
                promo_ppo_idx[p_i] = (to - 56) * 3 + (promo - 1)

        self.register_buffer("base_flat_idx", torch.tensor(base_idx, dtype=torch.long))
        self.register_buffer("promo_flat_idx", torch.tensor(promo_base_idx, dtype=torch.long))
        self.register_buffer("promo_ppo_idx", torch.tensor(promo_ppo_idx, dtype=torch.long))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b = feat.shape[0]
        sq = feat.flatten(2).transpose(1, 2)  # [B, 64, C]
        emb = F.gelu(self.emb_norm(self.emb_proj(sq)))
        q = self.wq(emb)
        k = self.wk(emb)
        logits_64x64 = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_pol)
        flat = logits_64x64.reshape(b, 4096)

        pol_1792 = flat.index_select(1, self.base_flat_idx)
        k_rank8 = k[:, 56:64, :]
        ppo_logits = self.ppo(k_rank8).reshape(b, 24).index_select(1, self.promo_ppo_idx)
        pol_66 = flat.index_select(1, self.promo_flat_idx) + ppo_logits
        return torch.cat([pol_1792, pol_66], dim=-1)


class ChessOutputHeads(nn.Module):
    """Maps a 2D feature map [B, C, 8, 8] to policy[B, 1858] and wdl[B, 3]."""

    def __init__(
        self,
        channels: int,
        policy_channels: int = 32,
        value_channels: int = 32,
        policy_type: str = "linear",
    ):
        super().__init__()
        self.policy_type = policy_type
        if policy_type == "attention":
            self.pol_head = AttentionPolicyHead(channels, d_pol=64)
        else:
            self.pol_conv = nn.Sequential(
                nn.Conv2d(channels, policy_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(policy_channels),
                nn.SiLU(),
            )
            self.pol_fc = nn.Linear(policy_channels * 64, LC0_POLICY_SIZE)

        self.val_conv = nn.Sequential(
            nn.Conv2d(channels, value_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(value_channels),
            nn.SiLU(),
        )
        self.val_fc1 = nn.Linear(value_channels * 64, 128)
        self.val_fc2 = nn.Linear(128, 3)

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.policy_type == "attention":
            policy = self.pol_head(feat)
        else:
            p = self.pol_conv(feat).flatten(1)
            policy = self.pol_fc(p)

        v = self.val_conv(feat).flatten(1)
        v = F.silu(self.val_fc1(v))
        wdl = self.val_fc2(v)
        return policy, wdl


# =============================================================================
# 3. THE 7 CHESS-ADAPTED ARCHITECTURES FROM Mq4NNOctober26
# =============================================================================

class SEBlock2D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))
        scale, shift = self.fc(s).chunk(2, dim=-1)
        return x * torch.sigmoid(scale).view(b, c, 1, 1) + shift.view(b, c, 1, 1)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


# --- 1) NeuralNetworkHoloTensor (HTH) ---
class ChessHoloTensor(nn.Module):
    """
    Adapts Form16 NeuralNetworkHoloTensor:
    - 64 spatial tokens (one per square) + learnable 2D positional embedding
    - Pre-Norm Transformer backbone
    - Bounded complex-phase holographic side-channel (cos/sin phase binding
      across the 64 squares) fused via gated residual before ChessOutputHeads.
    """

    def __init__(self, d_model: int = 192, n_layers: int = 6, n_heads: int = 6, holo_dim: int = 64):
        super().__init__()
        self.stem = nn.Conv2d(LC0_INPUT_PLANES, d_model, kernel_size=3, padding=1, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])

        # Holographic phase-binding side channel (real cos/sin representation for ONNX compatibility)
        self.phase_proj = nn.Linear(d_model, holo_dim)
        self.holo_out = nn.Linear(holo_dim * 2, d_model)
        self.fusion_gate = nn.Linear(d_model * 2, d_model)
        self.heads = ChessOutputHeads(d_model, policy_type="attention")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        tokens = self.stem(x).flatten(2).transpose(1, 2) + self.pos_emb  # [B, 64, D]
        h = tokens
        for blk in self.blocks:
            h = blk(h)

        # Complex phase superposition over squares: exp(i * phase)
        theta = self.phase_proj(tokens)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        # Global holographic context broadcast back to each square
        holo_global = torch.cat([cos_t.mean(dim=1, keepdim=True), sin_t.mean(dim=1, keepdim=True)], dim=-1)
        holo_local = torch.cat([cos_t, sin_t], dim=-1) + holo_global
        holo_feat = torch.tanh(self.holo_out(holo_local))

        g = torch.sigmoid(self.fusion_gate(torch.cat([h, holo_feat], dim=-1)))
        fused = g * h + (1.0 - g) * holo_feat
        feat_2d = fused.transpose(1, 2).reshape(b, -1, 8, 8)
        return self.heads(feat_2d)


# --- 2) NeuralNetworkPatchTST ---
class ChessPatchTST(nn.Module):
    """
    Adapts NeuralNetworkPatchTST:
    - Splits 8x8 board into non-overlapping 2x2 spatial patches (16 tokens)
    - Multi-layer Transformer over spatial patches + pixel-shuffle upsample to 8x8
    """

    def __init__(self, d_model: int = 192, n_layers: int = 6, n_heads: int = 6, patch_size: int = 2):
        super().__init__()
        self.patch_size = patch_size
        n_patches = (8 // patch_size) ** 2
        self.patch_embed = nn.Conv2d(LC0_INPUT_PLANES, d_model, kernel_size=patch_size, stride=patch_size)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(d_model, d_model, kernel_size=patch_size, stride=patch_size, bias=False),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.heads = ChessOutputHeads(d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        g = 8 // self.patch_size
        p = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_emb
        for blk in self.blocks:
            p = blk(p)
        feat = p.transpose(1, 2).reshape(b, -1, g, g)
        feat_2d = self.upsample(feat)
        return self.heads(feat_2d)


# --- 3) Form12 Tensor (HHM) ---
class ChessHHM(nn.Module):
    """
    Adapts Form12 Tensor / NeuralNetworkHolo (HHM):
    - Dense per-square token embedding + Pre-Norm Transformer
    - Fractional-power phase-space hologram readout anchored to square tokens.
    """

    def __init__(self, d_model: int = 192, n_layers: int = 6, n_heads: int = 6):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Conv2d(LC0_INPUT_PLANES, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.phase_scale = nn.Parameter(torch.ones(1, 1, d_model) * 0.5)
        self.norm = nn.LayerNorm(d_model)
        self.heads = ChessOutputHeads(d_model, policy_type="attention")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        h = self.in_proj(x).flatten(2).transpose(1, 2) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        # Holographic phase modulation residual
        phase = h * self.phase_scale
        h = self.norm(h + torch.cos(phase) * 0.1 + torch.sin(phase) * 0.1)
        feat_2d = h.transpose(1, 2).reshape(b, -1, 8, 8)
        return self.heads(feat_2d)


# --- 4) NeuralNetworkTCN (Transposed to 2D) ---
class DilatedResBlock2D(nn.Module):
    def __init__(self, channels: int, dilation: int = 1, use_se: bool = True):
        super().__init__()
        pad = dilation
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock2D(channels) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.mish(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.mish(x + h)


class ChessTCN2D(nn.Module):
    """
    Adapts NeuralNetworkTCN to 2D:
    - Stack of dilated 2D residual blocks (dilations cycling 1, 2, 1, 2...) with SE.
    - Closest architecture to LC0 SE-ResNet, ideal for mcts_extended and hybrid_mcts.
    """

    def __init__(self, channels: int = 192, n_blocks: int = 12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(LC0_INPUT_PLANES, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Mish(),
        )
        self.blocks = nn.ModuleList([
            DilatedResBlock2D(channels, dilation=(1 if i % 2 == 0 else 2), use_se=True)
            for i in range(n_blocks)
        ])
        self.heads = ChessOutputHeads(channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.heads(h)


# --- 5) NeuralNetworkGNN (Adapted to 64-square Chess Graph) ---
def build_chess_adjacency() -> torch.Tensor:
    """Normalized 64x64 adjacency matrix connecting squares by queen + knight moves + self-loop."""
    adj = torch.eye(64, dtype=torch.float32)
    for f in range(64):
        fx, fy = f & 7, f >> 3
        for t in range(64):
            if f == t:
                continue
            tx, ty = t & 7, t >> 3
            dx, dy = abs(tx - fx), abs(ty - fy)
            if dx == 0 or dy == 0 or dx == dy or (dx == 1 and dy == 2) or (dx == 2 and dy == 1):
                adj[f, t] = 1.0
    deg = adj.sum(dim=-1, keepdim=True)
    return adj / deg


class ChessGNNLayer(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.msg_lin = nn.Linear(d_model, d_model, bias=False)
        self.self_lin = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # h: [B, 64, D], adj: [64, 64]
        neigh = torch.matmul(adj, self.msg_lin(h))
        self_feat = self.self_lin(h)
        g = torch.sigmoid(self.gate(torch.cat([self_feat, neigh], dim=-1)))
        out = g * neigh + (1.0 - g) * self_feat
        return self.norm(h + F.gelu(out))


class ChessGNN(nn.Module):
    """Adapts NeuralNetworkGNN to a 64-node chess graph with queen+knight edges."""

    def __init__(self, d_model: int = 192, n_layers: int = 8):
        super().__init__()
        self.register_buffer("adj", build_chess_adjacency())
        self.in_proj = nn.Linear(LC0_INPUT_PLANES, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.layers = nn.ModuleList([ChessGNNLayer(d_model) for _ in range(n_layers)])
        self.heads = ChessOutputHeads(d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        h = self.in_proj(x.flatten(2).transpose(1, 2)) + self.pos_emb
        for layer in self.layers:
            h = layer(h, self.adj)
        feat_2d = h.transpose(1, 2).reshape(b, -1, 8, 8)
        return self.heads(feat_2d)


# --- 6) NeuralNetworkXLSTM ---
class ChessXLSTMBlock(nn.Module):
    """
    mLSTM-inspired parallelizable exponential-gated block over 64 squares:
    uses local 2D conv context + exponential-gated key/value mixing.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.conv_local = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.proj_qkv = nn.Linear(d_model, d_model * 3)
        self.gate_in = nn.Linear(d_model, d_model)
        self.gate_out = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b = h.shape[0]
        n = self.norm(h)
        spatial = F.silu(self.conv_local(n.transpose(1, 2).reshape(b, -1, 8, 8))).flatten(2).transpose(1, 2)
        q, k, v = self.proj_qkv(spatial).chunk(3, dim=-1)
        # Bounded exponential-style gating (stabilized)
        i_gate = torch.exp(torch.clamp(self.gate_in(n), -4.0, 2.0))
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1]), dim=-1)
        mem = torch.matmul(attn, v * i_gate)
        o_gate = torch.sigmoid(self.gate_out(n))
        return h + self.out_proj(o_gate * mem)


class ChessXLSTM(nn.Module):
    """
    Adapts NeuralNetworkXLSTM:
    - Variable Selection Network (VSN) gating over the 112 input planes
    - Stack of mLSTM-style 2D/64-square blocks.
    """

    def __init__(self, d_model: int = 192, n_layers: int = 6):
        super().__init__()
        self.vsn_gate = nn.Sequential(
            nn.Linear(LC0_INPUT_PLANES, LC0_INPUT_PLANES),
            nn.Sigmoid(),
        )
        self.stem = nn.Conv2d(LC0_INPUT_PLANES, d_model, kernel_size=3, padding=1, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.blocks = nn.ModuleList([ChessXLSTMBlock(d_model) for _ in range(n_layers)])
        self.heads = ChessOutputHeads(d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        plane_summary = x.mean(dim=(2, 3))
        vsn = self.vsn_gate(plane_summary).view(b, LC0_INPUT_PLANES, 1, 1)
        x_gated = x * vsn

        h = self.stem(x_gated).flatten(2).transpose(1, 2) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        feat_2d = h.transpose(1, 2).reshape(b, -1, 8, 8)
        return self.heads(feat_2d)


# --- 7) NeuralNetworkRAPID ---
class ChessRAPID(nn.Module):
    """
    Adapts NeuralNetworkRAPID:
    - Multi-scale spatial decomposition (local 3x3 + pooled 4x4/2x2 upsampled)
    - Dilated TCN2D branch + Gated SSM-like global branch
    - Soft Top-2 Mixture-of-Experts (MoE) regime routing.
    """

    def __init__(self, channels: int = 160, n_experts: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(LC0_INPUT_PLANES, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )
        # Multi-scale decomposition
        self.pool_branch = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Upsample(size=(8, 8), mode="bilinear", align_corners=False),
        )
        # TCN2D branch
        self.tcn_branch = nn.Sequential(
            DilatedResBlock2D(channels, dilation=1, use_se=True),
            DilatedResBlock2D(channels, dilation=2, use_se=True),
        )
        # MoE Experts
        self.router = nn.Linear(channels, n_experts)
        self.experts = nn.ModuleList([DilatedResBlock2D(channels, dilation=1, use_se=False) for _ in range(n_experts)])
        self.heads = ChessOutputHeads(channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = self.stem(x)
        ms = self.pool_branch(h0)
        h = self.tcn_branch(h0 + ms)

        # Top-2 soft routing over experts (ONNX-friendly via topk + mask)
        logits = self.router(h.mean(dim=(2, 3)))  # [B, E]
        top2_vals, top2_idx = torch.topk(logits, k=2, dim=-1)
        top2_weights = torch.softmax(top2_vals.float(), dim=-1)
        weights = torch.zeros_like(logits, dtype=top2_weights.dtype).scatter_(-1, top2_idx, top2_weights)

        expert_outs = torch.stack([exp(h) for exp in self.experts], dim=1)  # [B, E, C, 8, 8]
        out = (expert_outs * weights.to(expert_outs.dtype).view(-1, len(self.experts), 1, 1, 1)).sum(dim=1)
        return self.heads(out)


class SEResBlock2D(nn.Module):
    """Classic LC0-style SE-ResNet block (always dilation=1, 3x3 Conv2D + BN + ReLU + SE)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock2D(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.relu(x + h)


class ChessSEResNet(nn.Module):
    """Classic LC0-style SE-ResNet (dilation=1 always) + Attention Policy Head."""

    def __init__(self, channels: int = 128, n_blocks: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(LC0_INPUT_PLANES, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList([SEResBlock2D(channels) for _ in range(n_blocks)])
        self.heads = ChessOutputHeads(channels, policy_type="attention")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.heads(h)


def build_model(arch: str, width: int = 192, depth: int = 6) -> nn.Module:
    arch = arch.lower()
    if arch == "seresnet":
        return ChessSEResNet(channels=width, n_blocks=depth)
    if arch == "holotensor":
        return ChessHoloTensor(d_model=width, n_layers=depth, n_heads=max(4, width // 32))
    if arch == "patchtst":
        return ChessPatchTST(d_model=width, n_layers=depth, n_heads=max(4, width // 32))
    if arch == "hhm":
        return ChessHHM(d_model=width, n_layers=depth, n_heads=max(4, width // 32))
    if arch == "tcn2d":
        return ChessTCN2D(channels=width, n_blocks=depth)
    if arch == "gnn":
        return ChessGNN(d_model=width, n_layers=depth)
    if arch == "xlstm":
        return ChessXLSTM(d_model=width, n_layers=depth)
    if arch == "rapid":
        return ChessRAPID(channels=width)
    raise ValueError(f"Unknown architecture: {arch}")


# =============================================================================
# 4. TEACHER WRAPPER (ONNX Runtime, auto-converting .pb/.pb.gz via lc0.exe)
# =============================================================================

class OnnxTeacher:
    def __init__(self, weights_path: str, use_cuda: bool = True):
        import onnxruntime as ort

        src = Path(weights_path)
        if not src.exists():
            raise FileNotFoundError(f"Teacher weights not found: {src}")

        onnx_path = src
        if src.suffix.lower() != ".onnx":
            cache_dir = src.parent / "onnx_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            onnx_path = cache_dir / f"{src.name}.onnx"
            if not onnx_path.exists():
                lc0_exe = self._find_lc0(src.parent)
                if not lc0_exe:
                    raise RuntimeError(
                        f"Teacher {src} is not .onnx and lc0.exe was not found to convert it."
                    )
                print(f"[Teacher] Converting {src.name} -> {onnx_path} via {lc0_exe} ...")
                subprocess.run(
                    [lc0_exe, "leela2onnx", f"--input={src}", f"--output={onnx_path}"],
                    check=True,
                )

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.in_type = self.session.get_inputs()[0].type
        out_names = [o.name for o in self.session.get_outputs()]
        self.policy_idx = next((i for i, n in enumerate(out_names) if "policy" in n.lower()), 0)
        self.value_idx = next(
            (i for i, n in enumerate(out_names) if "wdl" in n.lower() or "value" in n.lower()),
            min(1, len(out_names) - 1),
        )
        print(f"[Teacher] Loaded {onnx_path.name} | Providers={self.session.get_providers()}")

    @staticmethod
    def _find_lc0(hint_dir: Path) -> Optional[str]:
        candidates = [
            hint_dir / "lc0.exe",
            Path("build/Release/lc0.exe"),
            Path("release/lc0.exe"),
            shutil.which("lc0.exe") or "",
            shutil.which("lc0") or "",
        ]
        for c in candidates:
            if c and Path(c).exists():
                return str(c)
        return None

    def infer_batch(self, x_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        arr = x_np.astype(np.float16 if "float16" in self.in_type else np.float32)
        outs = self.session.run(None, {self.input_name: arr})
        pol = outs[self.policy_idx].astype(np.float32)
        val = outs[self.value_idx].astype(np.float32)
        if val.ndim == 1 or val.shape[1] == 1:
            # Convert scalar value [-1, 1] into soft WDL [W, D, L]
            v = np.clip(val.reshape(-1), -1.0, 1.0)
            w = np.clip((v + 1.0) * 0.5, 0.0, 1.0)
            l = 1.0 - w
            val = np.stack([w, np.zeros_like(w), l], axis=1)
        else:
            # Ensure probabilities if logits
            s = val.sum(axis=1, keepdims=True)
            if np.any(np.abs(s - 1.0) > 0.05):
                e = np.exp(val - val.max(axis=1, keepdims=True))
                val = e / e.sum(axis=1, keepdims=True)
        return pol, val


# =============================================================================
# 5. DATASET (PGN -> Cached NPZ Shards)
# =============================================================================

def prepare_npz_from_pgn(
    pgn_path: str,
    out_npz: str,
    max_positions: int = 50000,
    skip_positions: int = 0,
    teacher: Optional[OnnxTeacher] = None,
    teacher_batch: int = 128,
    student_input_format: int = 1,
    teacher_input_format: int = 1,
) -> None:
    import chess
    import chess.pgn

    xs_student: List[np.ndarray] = []
    xs_teacher: List[np.ndarray] = []
    teacher_mirrored: List[bool] = []
    legal_masks: List[np.ndarray] = []
    move_idxs: List[int] = []
    wdl_hard: List[int] = []
    skipped = 0

    with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
        while len(xs_student) < max_positions:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            res = game.headers.get("Result", "*")
            if res == "1-0":
                white_wdl = 0
            elif res == "0-1":
                white_wdl = 2
            elif res == "1/2-1/2":
                white_wdl = 1
            else:
                continue

            board = game.board()
            hist = [board.copy(stack=False)]
            for move in game.mainline_moves():
                p_idx = move_to_policy_index(move, board.turn)
                if p_idx >= 0:
                    if skipped < skip_positions:
                        skipped += 1
                    else:
                        xs_student.append(encode_board_history(hist[-8:], input_format=student_input_format))
                        lmask = np.zeros(LC0_POLICY_SIZE, dtype=bool)
                        for lm in board.legal_moves:
                            li = move_to_policy_index(lm, board.turn)
                            if li >= 0:
                                lmask[li] = True
                        legal_masks.append(lmask)
                        if teacher is not None:
                            teacher_mirrored.append(choose_transform(board, teacher_input_format))
                            if teacher_input_format != student_input_format:
                                xs_teacher.append(encode_board_history(hist[-8:], input_format=teacher_input_format))
                        move_idxs.append(p_idx)
                        # WDL from side-to-move perspective: 0=Win, 1=Draw, 2=Loss
                        if white_wdl == 1:
                            wdl_hard.append(1)
                        elif (white_wdl == 0 and board.turn == chess.WHITE) or (
                            white_wdl == 2 and board.turn == chess.BLACK
                        ):
                            wdl_hard.append(0)
                        else:
                            wdl_hard.append(2)

                        if len(xs_student) % 25000 == 0:
                            print(f"[Dataset] Encoded {len(xs_student)}/{max_positions} positions...", flush=True)

                board.push(move)
                hist.append(board.copy(stack=False))
                if len(xs_student) >= max_positions:
                    break

    if not xs_student:
        raise RuntimeError(f"No positions extracted from {pgn_path} (skip={skip_positions}).")

    x_arr = np.stack(xs_student, axis=0).astype(np.float16)
    legal_arr = np.stack(legal_masks, axis=0)
    move_arr = np.array(move_idxs, dtype=np.int32)
    wdl_arr = np.array(wdl_hard, dtype=np.int64)

    save_dict = {"x": x_arr, "legal_mask": legal_arr, "move_idx": move_arr, "wdl_hard": wdl_arr}

    if teacher is not None:
        t_inputs = np.stack(xs_teacher, axis=0) if xs_teacher else x_arr
        t_pol_list, t_wdl_list = [], []
        for i in range(0, len(t_inputs), teacher_batch):
            pol_b, wdl_b = teacher.infer_batch(t_inputs[i : i + teacher_batch])
            t_pol_list.append(pol_b.astype(np.float16))
            t_wdl_list.append(wdl_b.astype(np.float16))
        t_pol = np.concatenate(t_pol_list, axis=0)
        if any(teacher_mirrored):
            for idx_tr, tr_val in enumerate(teacher_mirrored):
                if tr_val:
                    t_pol[idx_tr] = t_pol[idx_tr][UNTRANSFORM_PERMS[tr_val]]
        t_pol[~legal_arr] = np.float16(-1e4)
        save_dict["teacher_policy"] = t_pol
        save_dict["teacher_wdl"] = np.concatenate(t_wdl_list, axis=0)

    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **save_dict)
    print(f"[Dataset] Saved {len(x_arr)} positions to {out_npz}")


class ChessShardDataset(Dataset):
    def __init__(self, npz_path: str):
        data = np.load(npz_path)
        self.x = data["x"]
        self.legal_mask = data["legal_mask"] if "legal_mask" in data else None
        self.move_idx = data["move_idx"]
        self.wdl_hard = data["wdl_hard"]
        self.has_teacher = "teacher_policy" in data and "teacher_wdl" in data
        self.t_pol = data["teacher_policy"] if self.has_teacher else None
        self.t_wdl = data["teacher_wdl"] if self.has_teacher else None

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.x[idx].astype(np.float32))
        lmask = (
            torch.from_numpy(self.legal_mask[idx])
            if self.legal_mask is not None
            else torch.ones(LC0_POLICY_SIZE, dtype=torch.bool)
        )
        m = int(self.move_idx[idx])
        w = int(self.wdl_hard[idx])
        if self.has_teacher:
            tp = torch.from_numpy(self.t_pol[idx].astype(np.float32))
            tw = torch.from_numpy(self.t_wdl[idx].astype(np.float32))
            return x, lmask, m, w, tp, tw
        return x, lmask, m, w


# =============================================================================
# 6. TRAINING & ONNX EXPORT
# =============================================================================

def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = build_model(args.arch, width=args.width, depth=args.depth).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] arch={args.arch} | width={args.width} | depth={args.depth} | params={n_params:,}")

    if args.resume_pt:
        if not Path(args.resume_pt).exists():
            raise FileNotFoundError(f"Checkpoint not found: {args.resume_pt}")
        model.load_state_dict(torch.load(args.resume_pt, map_location=device, weights_only=True))
        print(f"[Model] Resumed weights from {args.resume_pt}", flush=True)

    if args.export_only:
        export_onnx(model, args.out_onnx, fp16=args.fp16, device=device)
        return

    if args.pgn and not Path(args.dataset).exists():
        teacher = OnnxTeacher(args.teacher, use_cuda=not args.cpu) if args.teacher else None
        prepare_npz_from_pgn(
            pgn_path=args.pgn,
            out_npz=args.dataset,
            max_positions=args.max_positions,
            skip_positions=args.skip_positions,
            teacher=teacher,
            teacher_batch=args.batch_size,
            student_input_format=1,
            teacher_input_format=args.teacher_input_format,
        )

    ds = ChessShardDataset(args.dataset)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    temp = args.distill_temp

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in loader:
            if ds.has_teacher:
                x, lmask, m_idx, w_hard, t_pol, t_wdl = [b.to(device, non_blocking=True) for b in batch]
            else:
                x, lmask, m_idx, w_hard = [b.to(device, non_blocking=True) for b in batch]
                t_pol = t_wdl = None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                s_pol, s_wdl = model(x)
                s_pol_masked = s_pol.masked_fill(~lmask, -1e4)
                loss_pol_hard = F.cross_entropy(s_pol_masked, m_idx)
                loss_wdl_hard = F.cross_entropy(s_wdl, w_hard)

                if t_pol is not None and t_wdl is not None:
                    t_pol_masked = t_pol.masked_fill(~lmask, -1e4)
                    t_pol_prob = F.softmax(t_pol_masked / temp, dim=-1)
                    s_pol_logp = F.log_softmax(s_pol_masked / temp, dim=-1)
                    loss_pol_kd = F.kl_div(s_pol_logp, t_pol_prob, reduction="batchmean") * (temp * temp)
                    loss_wdl_kd = F.kl_div(F.log_softmax(s_wdl, dim=-1), t_wdl, reduction="batchmean")
                    loss = 0.7 * loss_pol_kd + 0.3 * loss_pol_hard + 0.7 * loss_wdl_kd + 0.3 * loss_wdl_hard
                else:
                    loss = loss_pol_hard + loss_wdl_hard

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item())

        print(f"Epoch {epoch:03d}/{args.epochs:03d} | Loss: {total_loss / max(1, len(loader)):.4f}")

    if args.save_pt:
        Path(args.save_pt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.save_pt)
    export_onnx(model, args.out_onnx, fp16=args.fp16, device=device)


def export_onnx(model: nn.Module, out_path: str, fp16: bool = False, device: torch.device = torch.device("cpu")) -> None:
    model.eval()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, LC0_INPUT_PLANES, 8, 8, device=device, dtype=torch.float32)

    if fp16:
        model = model.half()
        dummy = dummy.half()

    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["input"],
        output_names=["policy", "wdl"],
        dynamic_axes={"input": {0: "batch"}, "policy": {0: "batch"}, "wdl": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    # Ensure all weights are embedded in a single .onnx file (no external .onnx.data)
    import onnx

    proto = onnx.load(out_path, load_external_data=True)
    onnx.save_model(proto, out_path, save_as_external_data=False)
    ext_data = Path(str(out_path) + ".data")
    if ext_data.exists():
        ext_data.unlink()
    size_mb = Path(out_path).stat().st_size / (1024 * 1024)
    print(f"[Export] Saved single-file ONNX model to {out_path} ({size_mb:.2f} MB, fp16={fp16})")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & export AxiomChess neural networks")
    p.add_argument(
        "--arch",
        required=True,
        choices=["seresnet", "holotensor", "patchtst", "hhm", "tcn2d", "gnn", "xlstm", "rapid"],
        help="Architecture to train",
    )
    p.add_argument("--width", type=int, default=192, help="Model channels / d_model")
    p.add_argument("--depth", type=int, default=6, help="Number of blocks / layers")
    p.add_argument("--pgn", type=str, default="", help="Input PGN file to convert into dataset")
    p.add_argument("--dataset", type=str, default="training/data/shard.npz", help="Cached .npz dataset path")
    p.add_argument("--teacher", type=str, default="", help="Teacher .onnx or .pb/.pb.gz weights path")
    p.add_argument("--teacher-input-format", type=int, default=1, help="1=classical, 5=canonical (T82/BT3)")
    p.add_argument("--max-positions", type=int, default=50000)
    p.add_argument("--skip-positions", type=int, default=0, help="Skip first N positions in PGN (for multi-shard)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--distill-temp", type=float, default=1.5)
    p.add_argument("--resume-pt", type=str, default="", help="Load .pt weights to continue training on new shard")
    p.add_argument("--save-pt", type=str, default="")
    p.add_argument("--out-onnx", type=str, default="weights/custom_axiom.onnx")
    p.add_argument("--fp16", action="store_true", help="Export ONNX in FP16")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--export-only", action="store_true", help="Skip training and export ONNX directly (smoke test)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
