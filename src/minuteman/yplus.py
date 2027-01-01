# Copyright (c) 2022-2026 Jared Magnusson
# SPDX-License-Identifier: Apache-2.0

r"""Flat-plate turbulent boundary layer y+ calculator."""

from dataclasses import dataclass

import numpy as np

from minuteman.utils.bounds_check import OutOfBoundsError, check_positive

_SCHLICHTING_LOG_COEFF = 2.0
_SCHLICHTING_OFFSET = 0.65
_SCHLICHTING_EXPONENT = -2.3
_WALL_SHEAR_FACTOR = 0.5


@dataclass(frozen=True)
class YPlusResult:
    """Outputs from a flat-plate turbulent y+ calculation."""

    reynolds: float
    skin_friction: float
    wall_shear_stress: float
    friction_velocity: float
    wall_spacing: float
    y_plus: float
    velocity: float
    density: float
    dynamic_viscosity: float
    length: float


def _flow_quantities(
    velocity: float,
    density: float,
    dynamic_viscosity: float,
    length: float,
) -> tuple[float, float, float, float]:
    check_positive(velocity)
    check_positive(density)
    check_positive(dynamic_viscosity)
    check_positive(length)

    reynolds = density * velocity * length / dynamic_viscosity
    base = _SCHLICHTING_LOG_COEFF * np.log10(reynolds) - _SCHLICHTING_OFFSET
    if base <= 0.0:
        raise OutOfBoundsError(
            "Reynolds number is too small for the Schlichting correlation"
        )

    skin_friction = float(base**_SCHLICHTING_EXPONENT)
    wall_shear_stress = float(
        _WALL_SHEAR_FACTOR * skin_friction * density * velocity**2
    )
    friction_velocity = float(np.sqrt(wall_shear_stress / density))
    return float(reynolds), skin_friction, wall_shear_stress, friction_velocity


def from_y_plus(
    velocity: float,
    density: float,
    dynamic_viscosity: float,
    length: float,
    y_plus: float,
) -> YPlusResult:
    """Compute first-cell wall spacing from a target y+ value.

    Uses the Schlichting skin-friction correlation for a turbulent flat plate.
    """
    check_positive(y_plus)
    reynolds, skin_friction, wall_shear_stress, friction_velocity = (
        _flow_quantities(velocity, density, dynamic_viscosity, length)
    )
    wall_spacing = y_plus * dynamic_viscosity / (density * friction_velocity)
    return YPlusResult(
        reynolds=reynolds,
        skin_friction=skin_friction,
        wall_shear_stress=wall_shear_stress,
        friction_velocity=friction_velocity,
        wall_spacing=wall_spacing,
        y_plus=y_plus,
        velocity=velocity,
        density=density,
        dynamic_viscosity=dynamic_viscosity,
        length=length,
    )


def from_wall_spacing(
    velocity: float,
    density: float,
    dynamic_viscosity: float,
    length: float,
    wall_spacing: float,
) -> YPlusResult:
    """Compute y+ from a given first-cell wall spacing.

    Uses the Schlichting skin-friction correlation for a turbulent flat plate.
    """
    check_positive(wall_spacing)
    reynolds, skin_friction, wall_shear_stress, friction_velocity = (
        _flow_quantities(velocity, density, dynamic_viscosity, length)
    )
    y_plus = density * friction_velocity * wall_spacing / dynamic_viscosity
    return YPlusResult(
        reynolds=reynolds,
        skin_friction=skin_friction,
        wall_shear_stress=wall_shear_stress,
        friction_velocity=friction_velocity,
        wall_spacing=wall_spacing,
        y_plus=y_plus,
        velocity=velocity,
        density=density,
        dynamic_viscosity=dynamic_viscosity,
        length=length,
    )
