# Copyright (c) 2022-2026 Jared Magnusson
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from minuteman import yplus
from minuteman.utils.bounds_check import OutOfBoundsError


def test_from_y_plus_standard_air():
    res = yplus.from_y_plus(
        velocity=50.0,
        density=1.225,
        dynamic_viscosity=1.7894e-5,
        length=1.0,
        y_plus=1.0,
    )
    assert np.isclose(res.reynolds, 3.422935e6, rtol=1e-5)
    assert np.isclose(res.skin_friction, 3.045209e-3, rtol=1e-5)
    assert np.isclose(res.wall_shear_stress, 4.662976, rtol=1e-5)
    assert np.isclose(res.friction_velocity, 1.951028, rtol=1e-5)
    assert np.isclose(res.wall_spacing, 7.487000e-6, rtol=1e-5)
    assert res.y_plus == 1.0


def test_round_trip():
    fwd = yplus.from_y_plus(
        velocity=100.0,
        density=1.0,
        dynamic_viscosity=1.8e-5,
        length=2.5,
        y_plus=30.0,
    )
    rev = yplus.from_wall_spacing(
        velocity=100.0,
        density=1.0,
        dynamic_viscosity=1.8e-5,
        length=2.5,
        wall_spacing=fwd.wall_spacing,
    )
    assert np.isclose(rev.y_plus, 30.0, rtol=1e-12)
    assert np.isclose(rev.reynolds, fwd.reynolds, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "velocity": 0.0,
            "density": 1.225,
            "dynamic_viscosity": 1.8e-5,
            "length": 1.0,
            "y_plus": 1.0,
        },
        {
            "velocity": 50.0,
            "density": -1.0,
            "dynamic_viscosity": 1.8e-5,
            "length": 1.0,
            "y_plus": 1.0,
        },
        {
            "velocity": 50.0,
            "density": 1.225,
            "dynamic_viscosity": 0.0,
            "length": 1.0,
            "y_plus": 1.0,
        },
        {
            "velocity": 50.0,
            "density": 1.225,
            "dynamic_viscosity": 1.8e-5,
            "length": -1.0,
            "y_plus": 1.0,
        },
        {
            "velocity": 50.0,
            "density": 1.225,
            "dynamic_viscosity": 1.8e-5,
            "length": 1.0,
            "y_plus": 0.0,
        },
    ],
)
def test_from_y_plus_rejects_nonpositive(kwargs):
    with pytest.raises(OutOfBoundsError):
        yplus.from_y_plus(**kwargs)


def test_from_wall_spacing_rejects_nonpositive():
    with pytest.raises(OutOfBoundsError):
        yplus.from_wall_spacing(
            velocity=50.0,
            density=1.225,
            dynamic_viscosity=1.8e-5,
            length=1.0,
            wall_spacing=0.0,
        )


def test_rejects_tiny_reynolds():
    with pytest.raises(OutOfBoundsError):
        yplus.from_y_plus(
            velocity=1.0,
            density=1.0,
            dynamic_viscosity=1.0,
            length=1.0,
            y_plus=1.0,
        )
