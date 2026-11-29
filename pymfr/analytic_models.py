"""Analytic magnetic flux rope models.

Flux rope coordinate system: 
- x: spacecraft path in the cross section
- y: vertical direction of the cross section
- z: flux rope axis
x = y = 0 is the cross section center. A spacecraft travels along y = y0.
"""

import numpy as np
import scipy.special
from beartype import beartype
from jaxtyping import Float, Real, jaxtyped


# TODO consider renaming the arguments to consistently use full names or acronyms
@jaxtyped(typechecker=beartype)
def circular_boundary_crossings(
    y0: Real[np.ndarray, "*batch"] | float, radius: float
) -> tuple[Float[np.ndarray, "*batch"], Float[np.ndarray, "*batch"]]:
    """Find where the line y = y0 crosses a circular cross section.

    Args:
        y0: Impact parameter [length units].
        radius: Cross section radius [length units].

    Returns:
        Tuple (x0, x1), with x0 <= x1.

    Raises:
        ValueError: If |y0| > radius for any y0.
    """
    y0 = np.asarray(y0, dtype=float)
    if np.any(np.abs(y0) > radius):
        raise ValueError(f"|y0| must be <= radius = {radius}, got y0 = {y0}")
    # from x^2 + y0^2 = r0^2
    x0 = np.sqrt(radius**2 - y0**2)
    return np.asarray(-x0), np.asarray(x0)


# TODO radians or degrees?
@jaxtyped(typechecker=beartype)
def elliptical_boundary_crossings(
    y0: Real[np.ndarray, "*batch"] | float, radius: float, roll: float, delta: float
) -> tuple[Float[np.ndarray, "*batch"], Float[np.ndarray, "*batch"]]:
    """Find where the line y = y0 crosses an elliptical cross section.

    Args:
        y0: Impact parameter [length units].
        radius: Cross section radius [length units].
        roll: Roll angle [radians].
        delta: Cross section aspect ratio.

    Returns:
        Tuple (x0, x1), with x0 <= x1.
    """
    # TODO verify this derivation
    # a point (x, y0) on the path maps to model coordinates
    #   x_L = cos(roll) x + sin(roll) y0
    #   z_L = sin(roll) x - cos(roll) y0
    # and lies on the boundary when x_L^2 / delta^2 + z_L^2 = R^2.
    # Expanding gives a x^2 + b x + c = 0 with
    #   a = cos^2(roll) / delta^2 + sin^2(roll)
    #   b = 2 y0 sin(roll) cos(roll) (1 / delta^2 - 1)
    #   c = y0^2 (sin^2(roll) / delta^2 + cos^2(roll)) - R^2
    y0 = np.asarray(y0, dtype=float)
    cos_roll = np.cos(roll)
    sin_roll = np.sin(roll)
    a = cos_roll**2 / delta**2 + sin_roll**2
    b = 2 * y0 * sin_roll * cos_roll * (1 / delta**2 - 1)
    c = y0**2 * (sin_roll**2 / delta**2 + cos_roll**2) - radius**2
    sqrt_discriminant = np.sqrt(b**2 - 4 * a * c)
    x0 = (-b - sqrt_discriminant) / (2 * a)
    x1 = (-b + sqrt_discriminant) / (2 * a)
    return np.asarray(x0), np.asarray(x1)


@jaxtyped(typechecker=beartype)
def gold_hoyle(
    x: Real[np.ndarray, "#*batch"] | float,
    y: Real[np.ndarray, "#*batch"] | float,
    B0: Real[np.ndarray, "#*batch"] | float,
    T0: Real[np.ndarray, "#*batch"] | float,
) -> Float[np.ndarray, "*batch 3"]:
    """Evaluate the Gold-Hoyle (uniform-twist) flux rope model.

    The model is given by:

        r = np.sqrt(x**2 + y**2)
        Bphi = B0 * T0 * r / (1 + T0**2 * r**2)
        angle = np.arctan2(y, x)
        Bx = -np.sin(angle) * Bphi
        By = np.cos(angle) * Bphi
        Bz = B0 / (1 + T0**2 * r**2)

    In Cartesian coordinates, sin(angle) = y/r and cos(angle) = x/r, so this
    simplifies to:

        denom = 1 + T0**2 * (x**2 + y**2)
        Bx = -B0 * T0 * y / denom
        By = B0 * T0 * x / denom
        Bz = B0 / denom

    Args:
        x: x coordinate [length units].
        y: y coordinate [length units].
        B0: Central axial field [arbitrary units].
        T0: Angular twist [radians/length].

    Returns:
        Field vectors (Bx, By, Bz), in the units of B0.

    References:
        Gold, T., & Hoyle, F. (1960). On the origin of solar flares. MNRAS,
        120, 89-105. https://doi.org/10.1093/mnras/120.2.89
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    denom = 1 + T0**2 * (x**2 + y**2)
    Bz = B0 / denom
    Bx = -B0 * T0 * y / denom
    By = B0 * T0 * x / denom
    return np.stack([Bx, By, Bz], axis=-1)


@jaxtyped(typechecker=beartype)
def lundquist(
    x: Real[np.ndarray, "#*batch"] | float,
    y: Real[np.ndarray, "#*batch"] | float,
    alpha: Real[np.ndarray, "#*batch"] | float,
    B0: Real[np.ndarray, "#*batch"] | float,
) -> Float[np.ndarray, "*batch 3"]:
    """Evaluate the Lundquist (linear force-free) flux rope model.

    Bz = B0 J0(alpha r) and Bphi = B0 J1(alpha r).

    Args:
        x: x coordinate [length units].
        y: y coordinate [length units].
        alpha: Force-free parameter [1/length].
        B0: Central axial field [arbitrary units].

    Returns:
        Field vectors (Bx, By, Bz), in the units of B0.

    References:
        Lundquist, S. (1950). Magnetohydrostatic fields. Arkiv för Fysik, 2,
        361-365. (no DOI)
        Burlaga, L. F. (1988). Magnetic clouds and force-free fields with
        constant alpha. JGR, 93(A7), 7217-7224.
        https://doi.org/10.1029/JA093iA07p07217
    """
    r = np.sqrt(x**2 + y**2)
    bz = B0 * scipy.special.jv(0, alpha * r)
    bphi = B0 * scipy.special.jv(1, alpha * r)
    angle = np.arctan2(y, x)
    return np.stack([-np.sin(angle) * bphi, np.cos(angle) * bphi, bz], axis=-1)


@jaxtyped(typechecker=beartype)
def elphic_russel(
    x: Real[np.ndarray, "*batch"] | float,
    y: Real[np.ndarray, "*batch"] | float,
    b: float,
    a: float,
    B0: float,
) -> Float[np.ndarray, "*batch 3"]:
    """Evaluate the Elphic-Russell flux rope model.

    Args:
        x: x coordinate [length units].
        y: y coordinate [length units].
        b: Cross section radius [length units].
        a: Twist scale length [length units].
        B0: Central field [arbitrary units].

    Returns:
        Field vectors (Bx, By, Bz), in the units of B0.

    Raises:
        AssertionError: If any point lies outside the radius b.

    References:
        Elphic, R. C., & Russell, C. T. (1983). Magnetic flux ropes in the
        Venus ionosphere: Observations and models. JGR, 88(A1), 58-72.
        https://doi.org/10.1029/JA088iA01p00058
    """
    r = np.sqrt(x**2 + y**2)
    assert np.all(r <= b)
    Br = B0 * np.exp(-(r**2) / b**2)
    alpha = np.pi / 2 * (1 - np.exp(-(r**2) / a**2))
    Bz = Br * np.cos(alpha)
    Bphi = Br * np.sin(alpha)
    angle = np.arctan2(y, x)
    return np.stack([-np.sin(angle) * Bphi, np.cos(angle) * Bphi, Bz], axis=-1)


@jaxtyped(typechecker=beartype)
def elliptical_cylindrical(
    x: Real[np.ndarray, " n"],
    y: Real[np.ndarray, " n"],
    B0: float,
    R: float,
    C10: float,
    roll: float,
    delta: float,
    tau: float,
) -> Float[np.ndarray, "n 3"]:
    """Evaluate the elliptic-cylindrical flux rope model.

    Args:
        x: x coordinate [length units].
        y: y coordinate [length units].
        B0: Central axial field [arbitrary units].
        R: Cross section radius [length units].
        C10: Twist parameter.
        roll: Roll angle [radians].
        delta: Cross section aspect ratio.
        tau: Axial field profile parameter.

    Returns:
        Field vectors (Bx, By, Bz), in the units of B0.

    References:
        Nieves-Chinchilla, T., Linton, M. G., Hidalgo, M. A., & Vourlidas, A.
        (2018). Elliptic-cylindrical analytical flux rope model for magnetic
        clouds. ApJ, 861, 139. https://doi.org/10.3847/1538-4357/aac951
    """
    # in the paper, y is the axial component and x and z span the cross section such that the distortion is along the z axis.
    # here we want x to be spacecraft path in cross section, y to be vertical component of cross section, and z to be axial component
    # the paper provides a rotation matrix given the axis orientation and roll
    # set phi = 0 and theta = 90 degrees, we get cos(phi) = sin(theta) = 1 and cos(theta) = sin(phi) = 0, hence:
    # [cos(roll)    0    sin(roll);  sin(roll)    0    -cos(roll);  0    1    0]
    # i.e. the old y axis becomes the new z axis, whereas the other two axes appear to be a clockwise rotation by roll around the new z axis
    # so if roll = 0 or pi then the spacecraft travels along the model x axis, and if roll = +-pi/2 then along the model z axis
    model_to_xyz = np.array(
        [[np.cos(roll), 0, np.sin(roll)], [np.sin(roll), 0, -np.cos(roll)], [0, 1, 0]]
    )
    xyz_to_model = model_to_xyz.T

    # apply matrix multiplication by multiplying first and second columns by x and y and then adding. shape should be (N, 3)
    model_position_cartesian = (
        xyz_to_model[:, 0][None, :] * x[:, None]
        + xyz_to_model[:, 1][None, :] * y[:, None]
    )

    # x_model = delta r cos(phi) and z_model = r sin(phi), so tan(phi) = z_model/(x_model/delta), hence phi = arctan2(z_model, x_model/delta)
    phi = np.arctan2(
        model_position_cartesian[:, 2], model_position_cartesian[:, 0] / delta
    )

    # r^2 = (z_model^2 + x_model^2 / delta^2)
    r = np.sqrt(
        model_position_cartesian[:, 2] ** 2
        + model_position_cartesian[:, 0] ** 2 / delta**2
    )

    # normalized radius
    r_bar = r / R

    B10 = B0 / tau / delta

    B_axial = delta * B10 * (tau - r_bar**2)

    h = np.sqrt(delta**2 * np.sin(phi) ** 2 + np.cos(phi) ** 2)
    B_poloidal = -((2 * delta * h) / (delta**2 + 1)) * (B10 / C10) * r_bar

    basis_poloidal = (
        np.stack([-delta * np.sin(phi), np.zeros_like(phi), np.cos(phi)], axis=-1)
        / h[:, None]
    )

    Bx, By = tuple((model_to_xyz @ (basis_poloidal * B_poloidal[:, None]).T)[:2])
    return np.stack([Bx, By, B_axial], axis=-1)
