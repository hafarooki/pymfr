import numpy as np
import pytest
import scipy.special
from beartype import beartype
from jaxtyping import Float, TypeCheckError, jaxtyped
from pymfr.analytic_models import (
    circular_boundary_crossings,
    elliptical_boundary_crossings,
    elliptical_cylindrical,
    elphic_russel,
    gold_hoyle,
    lundquist,
)
from pytest import approx


def test_gold_hoyle():
    B0 = 10.0
    T0 = 1.5

    # at center, $\vec{B} = B_0 \hat{z}$
    assert gold_hoyle(x=0.0, y=0.0, B0=B0, T0=T0) == approx((0.0, 0.0, B0))

    # off-center test
    x = 50.0
    y = 20.0
    r = np.sqrt(x**2 + y**2)
    Bphi = B0 * T0 * r / (1 + T0**2 * r**2)
    angle = np.arctan2(y, x)
    Bx = -np.sin(angle) * Bphi
    By = np.cos(angle) * Bphi
    Bz = B0 / (1 + T0**2 * r**2)
    assert gold_hoyle(x=x, y=y, B0=B0, T0=T0) == approx((Bx, By, Bz))


# Claude: (x, y, first param, second param) shapes; None means a python float
BROADCAST_SHAPES = [
    pytest.param((4, 5), (4, 5), (4, 5), (4, 5), id="all-equal"),
    pytest.param((4, 5), (4, 5), (4, 1), (4, 1), id="per-event-params"),
    pytest.param((1, 5), (1, 5), (4, 1), (4, 1), id="mutual-broadcast"),
    pytest.param((4, 5), (4, 5), (5,), (1, 5), id="trailing-params"),
    pytest.param((4, 5), None, None, (4, 1), id="mixed-floats"),
    pytest.param((5,), (5,), (3, 4, 1), (4, 1), id="extra-leading-dims"),
]

BROADCAST_MODELS = [
    pytest.param(gold_hoyle, ("B0", "T0"), id="gold_hoyle"),
    pytest.param(lundquist, ("alpha", "B0"), id="lundquist"),
]


def _random_arg(rng, shape):
    if shape is None:
        return float(rng.uniform(0.5, 2))
    return rng.uniform(0.5, 2, size=shape)


# TODO : AI stub
@pytest.mark.parametrize("model, param_names", BROADCAST_MODELS)
@pytest.mark.parametrize("x_shape, y_shape, p1_shape, p2_shape", BROADCAST_SHAPES)
def test_broadcast_matches_loop(model, param_names, x_shape, y_shape, p1_shape, p2_shape):
    rng = np.random.default_rng(0)
    names = ("x", "y", *param_names)
    shapes = (x_shape, y_shape, p1_shape, p2_shape)
    kwargs = {n: _random_arg(rng, s) for n, s in zip(names, shapes)}

    broadcast = model(**kwargs)

    # Claude: reference evaluates one point at a time with python floats
    expanded = np.broadcast_arrays(*kwargs.values())
    batch_shape = expanded[0].shape
    looped = np.array(
        [
            model(**{n: float(v) for n, v in zip(names, point)})
            for point in zip(*(a.ravel() for a in expanded))
        ]
    ).reshape(*batch_shape, 3)

    assert broadcast.shape == (*batch_shape, 3)
    assert broadcast == approx(looped)


# TODO : AI stub
@pytest.mark.parametrize("model, param_names", BROADCAST_MODELS)
@pytest.mark.parametrize("param_shape", [(3,), (4, 2), (2, 4, 5)])
def test_broadcast_rejects_incompatible_shapes(model, param_names, param_shape):
    p1, p2 = param_names
    with pytest.raises(TypeCheckError):
        model(
            x=np.ones((4, 5)),
            y=np.ones((4, 5)),
            **{p1: np.ones(param_shape), p2: 1.0},
        )


# Claude: the models rely on jaxtyping behavior for "#*batch" that its docs don't
# Claude: spell out; these pin it so a jaxtyping upgrade that changes it fails here.
def _broadcast_contract(out_batch_shape):
    @jaxtyped(typechecker=beartype)
    def f(
        a: Float[np.ndarray, "#*batch"], b: Float[np.ndarray, "#*batch"]
    ) -> Float[np.ndarray, "*batch 3"]:
        return np.zeros((*out_batch_shape, 3))

    return f


# TODO : AI stub
@pytest.mark.parametrize(
    "a_shape, b_shape, out_batch_shape",
    [
        ((4, 5), (4, 5), (4, 5)),
        ((4, 1), (1, 5), (4, 5)),
        ((4, 5), (5,), (4, 5)),
        ((4, 5), (), (4, 5)),
    ],
)
def test_jaxtyping_accepts_broadcast_return(a_shape, b_shape, out_batch_shape):
    _broadcast_contract(out_batch_shape)(np.ones(a_shape), np.ones(b_shape))


# TODO : AI stub
@pytest.mark.parametrize(
    "a_shape, b_shape, out_batch_shape",
    [
        # Claude: *batch binds to the running broadcast, not the first argument
        ((4, 1), (1, 5), (4, 1)),
        ((4, 1), (1, 5), (1, 5)),
        ((4, 5), (4, 5), (1, 5)),
        ((4, 5), (3,), (4, 5)),
    ],
)
def test_jaxtyping_rejects_non_broadcast_return(a_shape, b_shape, out_batch_shape):
    with pytest.raises(TypeCheckError):
        _broadcast_contract(out_batch_shape)(np.ones(a_shape), np.ones(b_shape))


# TODO : AI stub
def test_circular_boundary_crossings():
    # Claude: x^2 + y0^2 = R^2 with R = 5, y0 = 3 gives x = -4, 4
    assert circular_boundary_crossings(y0=3.0, radius=5.0) == approx([-4, 4])
    x0, x1 = circular_boundary_crossings(y0=np.array([0.0, 3.0]), radius=5.0)
    assert x0 == approx(np.array([-5, -4]))
    assert x1 == approx(np.array([5, 4]))

    with pytest.raises(ValueError):
        circular_boundary_crossings(y0=-6.0, radius=5.0)
    with pytest.raises(ValueError):
        circular_boundary_crossings(y0=np.array([0.0, 6.0]), radius=5.0)


# TODO : AI stub
def test_elliptical_boundary_crossings():
    radius = 5.0
    y0 = 3.0

    # Claude: roll = 0 means x_L = x and z_L = -y0, so x = +-delta sqrt(R^2 - y0^2)
    assert elliptical_boundary_crossings(
        y0=y0, radius=radius, roll=0.0, delta=0.5
    ) == approx([-2, 2])

    # Claude: roll = pi/2 means x_L = y0 and z_L = x, so x = +-sqrt(R^2 - y0^2 / delta^2)
    # Claude: = +-sqrt(25 - 2^2 / 0.5^2) = +-3
    assert elliptical_boundary_crossings(
        y0=2.0, radius=radius, roll=np.pi / 2, delta=0.5
    ) == approx([-3, 3])

    # Claude: a circle (delta = 1) looks the same at every roll, including |roll| > pi/2
    for roll in np.deg2rad([-120, 30, 90, 170]):
        assert elliptical_boundary_crossings(
            y0=y0, radius=radius, roll=roll, delta=1.0
        ) == approx(circular_boundary_crossings(y0=y0, radius=radius))


# TODO : AI stub
def test_lundquist():
    B0 = 5.0
    alpha = 2.0

    # Claude: at center, B = B0 z_hat since J0(0) = 1 and J1(0) = 0
    assert lundquist(x=0.0, y=0.0, alpha=alpha, B0=B0) == approx([0, 0, B0])

    # Claude: on the +x axis the azimuthal field points along +y
    r = 0.7
    assert lundquist(x=r, y=0.0, alpha=alpha, B0=B0) == approx(
        [0, B0 * scipy.special.jv(1, alpha * r), B0 * scipy.special.jv(0, alpha * r)]
    )


# TODO : AI stub
def test_elphic_russel():
    B0 = 10.0
    a = 3.0
    b = 2.0

    # Claude: at center, B = B0 z_hat
    assert elphic_russel(x=0.0, y=0.0, b=b, a=a, B0=B0) == approx([0, 0, B0])

    # Claude: on the +x axis the azimuthal field points along +y
    r = 1.5
    Br = B0 * np.exp(-(r**2) / b**2)
    twist = np.pi / 2 * (1 - np.exp(-(r**2) / a**2))
    assert elphic_russel(x=r, y=0.0, b=b, a=a, B0=B0) == approx(
        [0, Br * np.sin(twist), Br * np.cos(twist)]
    )

    with pytest.raises(AssertionError):
        elphic_russel(x=b + 1, y=0.0, b=b, a=a, B0=B0)


# TODO : AI stub
def test_elliptical_cylindrical():
    B0 = 10.0
    radius = 5.0
    roll = np.deg2rad(55)
    delta = 0.5

    # Claude: at center, B = B0 z_hat
    center = elliptical_cylindrical(
        np.array([0.0]), np.array([0.0]),
        B0=B0, R=radius, C10=1.0, roll=roll, delta=delta, tau=1.0,
    )
    assert center == approx(np.array([[0, 0, B0]]))

    # Claude: with tau = 1 the axial field vanishes on the boundary
    x0, x1 = elliptical_boundary_crossings(y0=1.0, radius=radius, roll=roll, delta=delta)
    boundary = elliptical_cylindrical(
        np.array([x0, x1]), np.array([1.0, 1.0]),
        B0=B0, R=radius, C10=1.0, roll=roll, delta=delta, tau=1.0,
    )
    assert boundary[:, 2] == approx([0, 0], abs=1e-9)
