"""Differentiable weighted Kabsch rigid alignment.

Unlike upstream ``boltz.model.loss.diffusionv2.weighted_rigid_align`` which
calls ``aligned_coords.detach_()``, this implementation preserves gradients
with respect to ``mobile_coords`` and supports decoupled alignment/measurement
domains (e.g., aligning on a rigid core while measuring RMSD on a pocket or
mobile loop).
"""

from __future__ import annotations

import torch
from torch import Tensor


def _expand_batch(tensor: Tensor, batch_size: int, ndim_expected: int) -> Tensor:
    """Broadcast a 1D/2D/3D tensor to match ``batch_size`` along dim 0."""
    if tensor.ndim == ndim_expected - 1:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[0] == 1 and batch_size > 1:
        tensor = tensor.expand(batch_size, *tensor.shape[1:])
    elif tensor.shape[0] != batch_size:
        msg = f"Batch size mismatch: expected 1 or {batch_size}, got {tensor.shape[0]}"
        raise ValueError(msg)
    return tensor


def differentiable_rigid_align(
    mobile_coords: Tensor,
    target_coords: Tensor,
    align_weights: Tensor | None = None,
    align_mask: Tensor | None = None,
    eps: float = 1e-6,
    return_transform: bool = False,
) -> Tensor | tuple[Tensor, Tensor, Tensor, Tensor]:
    """Rigidly align ``mobile_coords`` onto ``target_coords`` with full autograd support.

    Parameters
    ----------
    mobile_coords : Tensor
        Coordinates to be transformed, shape ``[B, M, 3]`` or ``[M, 3]``.
    target_coords : Tensor
        Reference target coordinates, shape ``[B, M, 3]``, ``[1, M, 3]``, or ``[M, 3]``.
    align_weights : Tensor, optional
        Per-atom non-negative alignment weights, shape ``[B, M]`` or ``[M]``.
        Defaults to uniform ones.
    align_mask : Tensor, optional
        Boolean or float mask selecting atoms used to estimate ``(R, t)``,
        shape ``[B, M]`` or ``[M]``. The resulting rigid transform is applied to
        ALL ``M`` atoms, supporting decoupled alignment and measurement masks.
    eps : float
        Numerical stabilizer for weight normalization and degenerate SVD protection.
    return_transform : bool
        If True, also returns ``(R, mobile_centroid, target_centroid)`` such that
        ``aligned = (mobile - mobile_centroid) @ R + target_centroid``.

    Returns
    -------
    Tensor or tuple
        Aligned coordinates of the same shape and dtype as ``mobile_coords``
        (or ``(aligned, R, mobile_centroid, target_centroid)`` when ``return_transform=True``).
    """
    squeeze_batch = False
    if mobile_coords.ndim == 2:
        mobile_coords = mobile_coords.unsqueeze(0)
        squeeze_batch = True
    if mobile_coords.ndim != 3 or mobile_coords.shape[-1] != 3:
        msg = f"mobile_coords must have shape [B, M, 3] or [M, 3], got {tuple(mobile_coords.shape)}"
        raise ValueError(msg)

    B, M, _ = mobile_coords.shape
    orig_dtype = mobile_coords.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    device_type = mobile_coords.device.type

    with torch.autocast(device_type=device_type, enabled=False):
        mob = mobile_coords.to(dtype=compute_dtype)
        tgt = _expand_batch(target_coords.to(device=mob.device, dtype=compute_dtype), B, 3)

        if align_weights is None:
            w = torch.ones((B, M), device=mob.device, dtype=compute_dtype)
        else:
            w = _expand_batch(
                align_weights.to(device=mob.device, dtype=compute_dtype), B, 2
            )

        if align_mask is not None:
            mask = _expand_batch(
                align_mask.to(device=mob.device, dtype=compute_dtype), B, 2
            )
            w = w * mask

        w_sum = w.sum(dim=-1, keepdim=True).clamp(min=eps)  # [B, 1]
        w_norm = (w / w_sum).unsqueeze(-1)  # [B, M, 1]

        mob_centroid = (mob * w_norm).sum(dim=-2, keepdim=True)  # [B, 1, 3]
        tgt_centroid = (tgt * w_norm).sum(dim=-2, keepdim=True)  # [B, 1, 3]

        P = mob - mob_centroid  # [B, M, 3]
        Q = tgt - tgt_centroid  # [B, M, 3]

        # Cross-covariance H = P^T W Q, shape [B, 3, 3]
        # We seek proper rotation R (det=+1) minimizing || P @ R - Q ||_W^2
        # which maximizes tr(R^T P^T W Q) = tr(R^T H) => R = U @ F @ Vh for H = U S Vh.
        H = torch.einsum("bmi,bm,bmj->bij", P, w / w_sum, Q)

        # Tiny asymmetric diagonal jitter prevents NaN backward when singular values coincide
        # (e.g., exact identity alignment mobile == target where H = c * I).
        jitter = torch.diag(
            torch.tensor([1.0, 2.0, 3.0], device=mob.device, dtype=compute_dtype)
        ) * (eps * 1e-2 if compute_dtype == torch.float64 else eps)
        U, _, Vh = torch.linalg.svd(H + jitter.unsqueeze(0))

        # Ensure proper rotation det(R) = +1 without in-place mutation
        det = torch.linalg.det(U @ Vh)  # [B]
        sign = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
        ones = torch.ones_like(sign)
        F_diag = torch.stack([ones, ones, sign], dim=-1)  # [B, 3]
        R = torch.einsum("bik,bk,bkj->bij", U, F_diag, Vh)  # [B, 3, 3]

        aligned = torch.einsum("bmi,bij->bmj", P, R) + tgt_centroid

    aligned = aligned.to(dtype=orig_dtype)
    if squeeze_batch:
        aligned = aligned.squeeze(0)
        R = R.squeeze(0)
        mob_centroid = mob_centroid.squeeze(0)
        tgt_centroid = tgt_centroid.squeeze(0)

    if return_transform:
        return aligned, R.to(dtype=orig_dtype), mob_centroid.to(dtype=orig_dtype), tgt_centroid.to(dtype=orig_dtype)
    return aligned
