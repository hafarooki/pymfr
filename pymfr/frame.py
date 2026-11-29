from typing import Literal, overload

import numpy as np
import torch
from array_api_compat import array_namespace
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor


@overload
def estimate_ht_frame(
    magnetic_field: torch.Tensor,
    electric_field: torch.Tensor,
    estimate_uncertainty: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def estimate_ht_frame(
    magnetic_field: torch.Tensor,
    electric_field: torch.Tensor,
    estimate_uncertainty: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


def estimate_ht_frame(
    magnetic_field: torch.Tensor,
    electric_field: torch.Tensor,
    estimate_uncertainty: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Estimate the DeHoffman-Teller (HT) frame based on magnetic field and electric field data such that
    the electric field in such a frame is zero.

    References:
    Paschmann, Gotz, and Bengt U. O. Sonnerup.
    “Proper Frame Determination and Walen Test.” ISSI Scientific Reports Series 8 (January 1, 2008): 65–74.

    :param magnetic_field: Tensor with shape ([B, ]N, 3).
    :param electric_field: Tensor with shape ([B, ]N, 3).
    If electric field measurements are unavailable, it can be estimates at -(v cross B).
    If available, electron velocity should be used to estimate the electric field.
    Otherwise, proton velocity can be used.
    :return Tensor with shape (B, 3)
    """

    assert magnetic_field.shape == electric_field.shape
    assert magnetic_field.dtype == electric_field.dtype
    assert len(magnetic_field.shape) >= 2
    assert magnetic_field.shape[-1] == 3
    assert magnetic_field.device == electric_field.device

    Bx, By, Bz = magnetic_field[..., 0], magnetic_field[..., 1], magnetic_field[..., 2]

    coefficients = [
        [By**2 + Bz**2, -Bx * By, -Bx * Bz],
        [-Bx * By, Bx**2 + Bz**2, -By * Bz],
        [-Bx * Bz, -By * Bz, Bx**2 + By**2],
    ]
    coefficient_matrix = torch.zeros(
        (*magnetic_field.shape[:-2], 3, 3),
        device=magnetic_field.device,
        dtype=magnetic_field.dtype,
    )
    for i in range(3):
        for j in range(3):
            coefficient_matrix[..., i, j] = coefficients[i][j].mean(dim=-1)

    # I am not sure why, but this seems to give better results than torch.linalg.lstsq on GPU
    # the pinv method is closer to the result form torch.linalg.lstsq on CPU and np.linalg.lstsq
    # furthermore, torch.linalg.lstsq sometimes give LinAlgError in batch mode the input matrix is not full rank,
    # even though it works fine if applied individually
    inverse_matrix = torch.linalg.pinv(coefficient_matrix, hermitian=True)
    dependent_values = torch.cross(electric_field, magnetic_field, dim=-1).mean(dim=-2)
    fitting_result = (inverse_matrix @ dependent_values.unsqueeze(-1)).squeeze(-1)

    if not estimate_uncertainty:
        return fitting_result

    remaining_electric_field = electric_field + torch.cross(
        fitting_result.unsqueeze(-2), magnetic_field, dim=-1
    )
    dependent_values = torch.cross(
        remaining_electric_field, magnetic_field, dim=-1
    ).mean(dim=-2)
    uncertainty = (inverse_matrix @ dependent_values.unsqueeze(-1)).squeeze(-1)

    return fitting_result, uncertainty


def estimate_ht2d_frame(
    magnetic_field: torch.tensor, electric_field: torch.tensor, axes: torch.tensor
):
    """
    Find the frame where the electric field along the axis is zero.
    Assumes that the covariance matrix of the magnetic field
    is invertible and that there is no perfect DeHoffman-Teller frame.
    If this becomes an issue, a possible solution would be to
    use least square solution instead of exactly solving
    the linear system, but that needs to be investigated first.

    References:
    Paschmann, Gotz, and Bengt U. O. Sonnerup.
    “Proper Frame Determination and Walen Test.” ISSI Scientific Reports Series 8 (January 1, 2008): 65–74.

    :param magnetic_field: Tensor with shape ([B, ]N, 3)
    :param electric_field: Tensor with shape ([B, ]N, 3)
    :param axes: Tensor with shape ([B, [M, ]], 3)
    The covariance matrices will be calculated once for
    each batch and then the frame will be calculated for each axis
    if multiple axes are provided.
    :return: Tensor with shape ([B, [M, ]], 3)
    """

    assert magnetic_field.shape == electric_field.shape
    assert magnetic_field.dtype == electric_field.dtype == axes.dtype
    assert len(magnetic_field.shape) >= 2
    assert magnetic_field.shape[-1] == axes.shape[-1] == 3
    assert magnetic_field.device == electric_field.device == axes.device
    multiple_axes = len(axes.shape) > 2
    if multiple_axes:
        assert axes.shape[:-2] == magnetic_field.shape[:-2]
    else:
        assert axes.shape[:-1] == magnetic_field.shape[:-2]

    MBB = _covariance(magnetic_field, magnetic_field)
    MBE = _covariance(magnetic_field, electric_field)
    solutions = torch.linalg.solve(MBB, MBE)

    if multiple_axes:
        # add extra dimension after batch dimensions for axes
        solutions = solutions.unsqueeze(-3).expand(
            *((-1,) * (len(axes.shape) - 2)), axes.shape[-2], -1, -1
        )

    frames = torch.cross(axes, (solutions @ axes.unsqueeze(-1)).squeeze(-1), dim=-1)
    return frames


@jaxtyped(typechecker=beartype)
def flux_rope_rotation[T: (np.ndarray, Tensor)](
    axis: Float[T, "*batch 3"],
    comoving_velocity: Float[T, "*batch 3"],
) -> Float[T, "*batch 3 3"]:
    """Compute rotation matrices for rotating into flux rope coordinates.

    Flux rope coordinate system: 
    - x: spacecraft path in the cross section
    - y: vertical direction of the cross section
    - z: flux rope axis

    The rotation has dimensions (xyz, ijk), where ijk is the coordinate
    system of `axis` and `comoving_velocity`. `rotation @ v` maps a column
    vector from ijk to xyz.

    Args:
        axis: Flux rope axis unit vector.
        comoving_velocity: Flux rope velocity in the same coordinate system as
            `axis`. Must not be parallel to `axis`.

    Returns:
        Rotation matrices.
    """
    xp = array_namespace(axis, comoving_velocity)

    def normalize(v):
        return v / xp.linalg.vector_norm(v, axis=-1, keepdims=True)

    z_axis = normalize(axis)
    x_axis = normalize(
        -(
            comoving_velocity
            - xp.sum(comoving_velocity * z_axis, axis=-1, keepdims=True) * z_axis
        )
    )
    y_axis = xp.linalg.cross(z_axis, x_axis)
    return xp.stack([x_axis, y_axis, z_axis], axis=-2)


def _covariance(a, b):
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert len(a.shape) >= 2

    d_a = a - a.mean(dim=-2, keepdim=True)
    d_b = b - b.mean(dim=-2, keepdim=True)
    matrix = torch.zeros(
        (*a.shape[:-2], a.shape[-1], a.shape[-1]), device=a.device, dtype=a.dtype
    )
    for i in range(3):
        for j in range(3):
            matrix[..., i, j] = (d_a[..., i] * d_b[..., j]).mean(dim=-1)
    return matrix
