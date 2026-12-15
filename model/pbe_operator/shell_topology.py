"""Radial-shell block topology of a classical atom-centred grid (atoms, shells, block sizes)."""

from __future__ import annotations

import torch


def _segment_sum(
    values: torch.Tensor, labels: torch.Tensor, segments: int
) -> torch.Tensor:
    output = values.new_zeros((segments, *values.shape[1:]))
    output.index_add_(0, labels, values)
    return output


def _structured_shell_topology(
    features: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Infer fixed complete radial-shell blocks without differentiating labels."""

    points = features["grid_coords"]
    centers = features["coarse_0_atomic_coords"]
    sizes = features["atomic_grid_sizes"].to(torch.long)
    point_atoms = torch.repeat_interleave(
        torch.arange(len(sizes), device=points.device), sizes
    )
    block_for_point = torch.empty(
        len(points), dtype=torch.long, device=points.device
    )
    block_atoms: list[int] = []
    block_shells: list[int] = []
    block_sizes: list[int] = []
    block = 0
    start = 0
    # Topology decisions are discrete properties of the parent rule.  Their
    # values are intentionally detached; all continuous weight/geometry paths
    # remain in Torch below.
    with torch.no_grad():
        for atom, size_tensor in enumerate(sizes):
            size = int(size_tensor)
            stop = start + size
            radii = torch.linalg.vector_norm(
                points[start:stop] - centers[atom], dim=-1
            )
            order = torch.argsort(radii)
            local_shell = torch.empty(
                size, dtype=torch.long, device=points.device
            )
            shell = -1
            previous: float | None = None
            for local_index in order.tolist():
                radius = float(radii[local_index])
                if (
                    previous is None
                    or abs(radius - previous)
                    > 1e-9 * max(1.0, abs(radius))
                ):
                    shell += 1
                    previous = radius
                local_shell[local_index] = shell
            for shell_index in range(shell + 1):
                mask = local_shell == shell_index
                global_indices = torch.nonzero(mask).flatten() + start
                block_for_point[global_indices] = block
                block_atoms.append(atom)
                block_shells.append(shell_index)
                block_sizes.append(int(mask.sum()))
                block += 1
            start = stop
    maximum_shell = _segment_sum(
        torch.ones(
            len(block_atoms), dtype=points.dtype, device=points.device
        ),
        torch.as_tensor(block_atoms, device=points.device),
        len(sizes),
    ).clamp_min(1.0)
    block_atom_tensor = torch.as_tensor(
        block_atoms, dtype=torch.long, device=points.device
    )
    shell_fraction = torch.as_tensor(
        block_shells, dtype=points.dtype, device=points.device
    ) / (maximum_shell[block_atom_tensor] - 1.0).clamp_min(1.0)
    return {
        "point_atoms": point_atoms,
        "point_blocks": block_for_point,
        "block_atoms": block_atom_tensor,
        "block_shells": torch.as_tensor(
            block_shells, dtype=torch.long, device=points.device
        ),
        "block_shell_fraction": shell_fraction,
        "block_sizes": torch.as_tensor(
            block_sizes, dtype=points.dtype, device=points.device
        ),
    }

