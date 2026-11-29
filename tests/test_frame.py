import numpy as np
import pytest
import torch

from pymfr.frame import flux_rope_rotation


@pytest.mark.parametrize("to_array", [np.asarray, torch.from_numpy], ids=["numpy", "torch"])
def test_flux_rope_rotation(to_array):
    # TODO AI stub, rewrite
    rng = np.random.default_rng(0)
    axis = rng.normal(size=(10, 3))
    frame = rng.normal(size=(10, 3)) * 400

    rotation = flux_rope_rotation(to_array(axis), to_array(frame))
    # Claude: output should stay in the input's array library
    assert type(rotation) is type(to_array(axis))
    rotation = np.asarray(rotation)
    assert rotation.shape == (10, 3, 3)

    # Claude: proper rotation (right-handed orthonormal rows)
    assert np.allclose(rotation @ np.swapaxes(rotation, -1, -2), np.eye(3))
    assert np.allclose(np.linalg.det(rotation), 1)

    unit_axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    assert np.allclose(rotation[..., 2, :], unit_axis)

    # Claude: in flux rope coordinates, the frame velocity has no y component
    # Claude: and points along -x (the spacecraft moves along +x relative to the rope)
    frame_rope = (rotation @ frame[:, :, None])[:, :, 0]
    assert np.allclose(frame_rope[:, 1], 0)
    assert np.all(frame_rope[:, 0] < 0)


def test_flux_rope_rotation_single_event():
    rotation = flux_rope_rotation(np.array([0.0, 0.0, 2.0]), np.array([400.0, 0.0, 0.0]))
    assert np.allclose(rotation, [[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
