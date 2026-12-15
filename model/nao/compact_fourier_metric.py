"""Positive-by-construction periodic Coulomb metric for compact auxiliaries."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
import hashlib
import math

import numpy as np
import torch
from scipy.special import spherical_jn

from model.nao.multipole_auxiliary import (
    CompactMultipoleBasis,
    _interpolate,
)
from model.nao.solid_harmonics import real_spherical_harmonics


def _reciprocal_waves(
    cell: torch.Tensor,
    shape: tuple[int, int, int],
) -> torch.Tensor:
    reciprocal = 2.0 * math.pi * torch.linalg.inv(cell).mT
    frequencies = [
        torch.fft.fftfreq(count, dtype=cell.dtype, device=cell.device) * count
        for count in shape
    ]
    wave = (
        torch.stack(torch.meshgrid(*frequencies, indexing="ij"), dim=-1)
        @ reciprocal
    ).reshape(-1, 3)
    return wave[wave.square().sum(dim=-1) > 0.0]


def _radial_fourier_bessel(
    shell,
    wave_norm: torch.Tensor,
    *,
    integration_spacing: float | None = None,
) -> torch.Tensor:
    if shell.density_coefficients is None:
        raise ValueError("compact shell lacks radial density coefficients")
    intervals = shell.density_coefficients.shape[0]
    cutoff = intervals * float(shell.spacing)
    requested_spacing = float(integration_spacing or shell.spacing)
    integration_intervals = max(1, int(math.ceil(cutoff / requested_spacing)))
    radius = torch.linspace(
        0.0,
        cutoff,
        integration_intervals + 1,
        dtype=wave_norm.dtype,
        device=wave_norm.device,
    )
    radial = _interpolate(
        shell.density_coefficients,
        radius,
        shell.spacing,
    )
    argument = np.outer(
        wave_norm.detach().cpu().numpy(),
        radius.detach().cpu().numpy(),
    )
    bessel = torch.as_tensor(
        spherical_jn(shell.angular, argument),
        dtype=wave_norm.dtype,
        device=wave_norm.device,
    )
    return torch.trapezoid(
        bessel[:, :, None] * radius[None, :, None].square() * radial[None],
        radius,
        dim=1,
    )


def _radial_fingerprint(shell) -> tuple:
    digest = hashlib.sha1(
        shell.density_coefficients.detach().cpu().numpy().tobytes()
    ).hexdigest()
    return (
        shell.angular,
        shell.radial_channels,
        shell.spacing,
        shell.cutoff,
        digest,
    )


@dataclass(frozen=True)
class PeriodicCompactFourierGramOperator:
    """Periodic compact metric represented as ``A^H A``."""

    basis: CompactMultipoleBasis
    centers: torch.Tensor
    cell: torch.Tensor
    reciprocal_shape: tuple[int, int, int]
    wave: torch.Tensor
    kernel: torch.Tensor
    shell_amplitudes: tuple[torch.Tensor, ...]

    @property
    def naux(self) -> int:
        return self.basis.naux

    def apply(self, coefficients: torch.Tensor) -> torch.Tensor:
        if coefficients.shape != (self.naux,):
            raise ValueError("auxiliary coefficient dimensions disagree")
        density = torch.zeros(
            len(self.wave),
            dtype=self.shell_amplitudes[0].dtype,
            device=coefficients.device,
        )
        for shell, amplitude in zip(
            self.basis.shells, self.shell_amplitudes, strict=True
        ):
            block = coefficients[shell.auxiliary_start : shell.auxiliary_stop]
            density = density + amplitude.reshape(len(self.wave), -1) @ block.to(
                amplitude.dtype
            )
        weighted = self.kernel.to(density.dtype) * density
        result = coefficients.new_zeros(self.naux)
        for shell, amplitude in zip(
            self.basis.shells, self.shell_amplitudes, strict=True
        ):
            block = torch.einsum(
                "gai,g->ai", amplitude.conj(), weighted
            ).real
            result[shell.auxiliary_start : shell.auxiliary_stop] = block.reshape(-1)
        return result

    def quadratic(self, coefficients: torch.Tensor) -> torch.Tensor:
        return torch.dot(coefficients, self.apply(coefficients))

    def amplitude_matrix(self) -> torch.Tensor:
        result = torch.zeros(
            len(self.wave),
            self.naux,
            dtype=self.shell_amplitudes[0].dtype,
            device=self.centers.device,
        )
        for shell, amplitude in zip(
            self.basis.shells, self.shell_amplitudes, strict=True
        ):
            result[
                :,
                shell.auxiliary_start : shell.auxiliary_stop,
            ] = amplitude.reshape(len(self.wave), -1)
        return result

    def dense(self) -> torch.Tensor:
        amplitude = self.amplitude_matrix()
        weighted = amplitude * self.kernel.sqrt().to(amplitude.dtype)[:, None]
        metric = torch.real(weighted.conj().mT @ weighted)
        return 0.5 * (metric + metric.mT)


def compile_periodic_compact_fourier_gram(
    basis: CompactMultipoleBasis,
    centers: torch.Tensor,
    cell: torch.Tensor,
    reciprocal_shape: tuple[int, int, int],
) -> PeriodicCompactFourierGramOperator:
    """Compile the authoritative FP64 periodic compact Coulomb reference."""

    if centers.dtype != torch.float64 or cell.dtype != torch.float64:
        raise ValueError("compact Fourier Gram reference requires FP64")
    wave = _reciprocal_waves(cell, reciprocal_shape)
    wave_norm = torch.linalg.vector_norm(wave, dim=-1)
    direction = wave / wave_norm[:, None]
    volume = torch.abs(torch.linalg.det(cell))
    kernel = 4.0 * math.pi / (volume * wave_norm.square())
    complex_dtype = torch.complex128
    amplitudes = []
    for shell in basis.shells:
        radial = _radial_fourier_bessel(shell, wave_norm)
        angular = real_spherical_harmonics(shell.angular, direction)
        phase = torch.exp(
            1j
            * (
                wave.to(complex_dtype)
                @ centers[shell.atom].to(complex_dtype)
            )
        )
        amplitude = (
            4.0
            * math.pi
            * (1j ** shell.angular)
            * phase[:, None, None]
            * radial.to(complex_dtype)[:, :, None]
            * angular.to(complex_dtype)[:, None, :]
        )
        amplitudes.append(amplitude)
    return PeriodicCompactFourierGramOperator(
        basis=basis,
        centers=centers,
        cell=cell,
        reciprocal_shape=tuple(int(value) for value in reciprocal_shape),
        wave=wave,
        kernel=kernel,
        shell_amplitudes=tuple(amplitudes),
    )


def periodic_compact_fourier_quadratic(
    basis: CompactMultipoleBasis,
    centers: torch.Tensor,
    cell: torch.Tensor,
    reciprocal_shape: tuple[int, int, int],
    coefficients: torch.Tensor,
    *,
    wave_chunk_size: int = 16384,
) -> torch.Tensor:
    """Stream a positive compact Coulomb quadratic without storing ``A``."""

    wave = _reciprocal_waves(cell, reciprocal_shape)
    volume = torch.abs(torch.linalg.det(cell))
    complex_dtype = torch.complex128
    result = coefficients.new_zeros(())
    radial_types = tuple(_radial_fingerprint(shell) for shell in basis.shells)
    shell_groups = {}
    for shell, radial_type in zip(
        basis.shells, radial_types, strict=True
    ):
        shell_groups.setdefault(radial_type, []).append(shell)
    for start in range(0, len(wave), wave_chunk_size):
        current = wave[start : start + wave_chunk_size]
        wave_norm = torch.linalg.vector_norm(current, dim=-1)
        direction = current / wave_norm[:, None]
        density = torch.zeros(
            len(current), dtype=complex_dtype, device=cell.device
        )
        radial_cache = {}
        angular_cache = {}
        for radial_type, shells in shell_groups.items():
            shell = shells[0]
            radial = radial_cache.get(radial_type)
            if radial is None:
                radial = _radial_fourier_bessel(shell, wave_norm)
                radial_cache[radial_type] = radial
            angular = angular_cache.get(shell.angular)
            if angular is None:
                angular = real_spherical_harmonics(shell.angular, direction)
                angular_cache[shell.angular] = angular
            group_centers = torch.stack(
                [centers[current_shell.atom] for current_shell in shells]
            )
            phase = torch.exp(
                1j
                * (
                    current.to(complex_dtype)
                    @ group_centers.to(complex_dtype).mT
                )
            )
            blocks = torch.stack(
                [
                    coefficients[
                        current_shell.auxiliary_start :
                        current_shell.auxiliary_stop
                    ].reshape(
                        current_shell.radial_channels,
                        current_shell.angular_channels,
                    )
                    for current_shell in shells
                ]
            ).to(complex_dtype)
            local = torch.einsum(
                "kr,km,srm->sk",
                radial.to(complex_dtype),
                angular.to(complex_dtype),
                blocks,
            )
            density = density + (
                4.0
                * math.pi
                * (1j ** shell.angular)
                * (phase * local.mT).sum(dim=-1)
            )
        result = result + torch.sum(
            (4.0 * math.pi / (volume * wave_norm.square()))
            * density.abs().square()
        )
    return result


def gram_body_frame_pair_block(
    shell_i,
    shell_j,
    separation: torch.Tensor,
    *,
    cell_length: float = 40.0,
    reciprocal_shape: tuple[int, int, int] = (96, 96, 96),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a canonical full compact Coulomb block and analytic ``d/dR``.

    The two centers are placed on the z axis in a periodic cell.  Cell and
    reciprocal-cutoff convergence are explicit certification parameters; no
    pair-table angular coupling is used.  Charged multipole blocks include
    periodic images and the selected G=0 convention, so this is not a
    free-space pair-table authority for those channels.
    """

    if separation.ndim != 0:
        raise ValueError("body-frame separation must be scalar")
    if separation.dtype != torch.float64:
        raise ValueError("Gram body-frame oracle requires FP64")
    left_size = shell_i.radial_channels * shell_i.angular_channels
    right_size = shell_j.radial_channels * shell_j.angular_channels
    left = replace(shell_i, atom=0, auxiliary_start=0)
    right = replace(shell_j, atom=1, auxiliary_start=left_size)
    basis = CompactMultipoleBasis(
        shells=(left, right),
        naux=left_size + right_size,
    )
    centers = separation.new_tensor(
        [
            [0.5 * cell_length, 0.5 * cell_length, 0.5 * cell_length],
            [0.5 * cell_length, 0.5 * cell_length, 0.5 * cell_length],
        ]
    )
    centers[1, 2] = centers[1, 2] + separation
    cell = torch.eye(
        3, dtype=separation.dtype, device=separation.device
    ) * cell_length
    operator = compile_periodic_compact_fourier_gram(
        basis, centers, cell, reciprocal_shape
    )
    amplitude_i, amplitude_j = operator.shell_amplitudes
    weighted_j = amplitude_j * operator.kernel.to(amplitude_j.dtype)[
        :, None, None
    ]
    block = torch.real(
        amplitude_i.reshape(len(operator.wave), -1).conj().mT
        @ weighted_j.reshape(len(operator.wave), -1)
    )
    derivative_j = (
        1j
        * operator.wave[:, 2, None, None].to(amplitude_j.dtype)
        * amplitude_j
    )
    derivative = torch.real(
        amplitude_i.reshape(len(operator.wave), -1).conj().mT
        @ (
            derivative_j
            * operator.kernel.to(derivative_j.dtype)[:, None, None]
        ).reshape(len(operator.wave), -1)
    )
    return block, derivative
