# Copyright (c) 2022-2026 Jared Magnusson
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface for flat-plate turbulent y+ calculations."""

import argparse

from minuteman import yplus
from minuteman.utils.cli import print_line_split, print_table_line


def _common_flow_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--velocity",
        "-u",
        type=float,
        required=True,
        metavar="x.x",
        help="Freestream velocity [m/s]",
    )
    common.add_argument(
        "--density",
        "-r",
        "--rho",
        type=float,
        required=True,
        metavar="x.x",
        help="Fluid density [kg/m^3]",
    )
    common.add_argument(
        "--viscosity",
        "--mu",
        "-m",
        dest="dynamic_viscosity",
        type=float,
        required=True,
        metavar="x.x",
        help="Dynamic viscosity [Pa*s]",
    )
    common.add_argument(
        "--length",
        "-l",
        type=float,
        required=True,
        metavar="x.x",
        help="Characteristic length [m]",
    )
    return common


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="yplus",
        description="Flat-plate turbulent boundary layer y+ calculator",
    )
    subparsers = parser.add_subparsers(
        description="choose one of the following", required=True
    )

    yp_parser = subparsers.add_parser(
        "wall-spacing",
        aliases=["ds", "y"],
        parents=[_common_flow_parser()],
        description="Compute first-cell wall spacing from a target y+",
        help="First-cell wall spacing from target y+",
    )
    yp_parser.add_argument(
        "y_plus", type=float, metavar="x.x", help="Target y+ value"
    )
    yp_parser.set_defaults(func=yplus.from_y_plus)

    ws_parser = subparsers.add_parser(
        "y-plus",
        aliases=["yp"],
        parents=[_common_flow_parser()],
        description="Compute y+ from a given first-cell wall spacing",
        help="y+ value from first-cell wall spacing",
    )
    ws_parser.add_argument(
        "wall_spacing",
        type=float,
        metavar="x.x",
        help="First-cell wall spacing [m]",
    )
    ws_parser.set_defaults(func=yplus.from_wall_spacing)

    parsed_args = parser.parse_args(args)
    kwargs = vars(parsed_args).copy()
    kwargs.pop("func")
    res = parsed_args.func(**kwargs)

    sym_width = 9
    print_line_split()
    print("MinuteMAN: Turbulent Flat-Plate y+ Calculator")
    print_line_split()
    print_table_line(
        name="Reynolds Number",
        symbol="Re_L",
        value=res.reynolds,
        sym_width=sym_width,
    )
    print_table_line(
        name="Skin Friction Coeff",
        symbol="Cf",
        value=res.skin_friction,
        sym_width=sym_width,
    )
    print_table_line(
        name="Wall Shear Stress",
        symbol="tau_w",
        value=res.wall_shear_stress,
        unit="Pa",
        sym_width=sym_width,
    )
    print_table_line(
        name="Friction Velocity",
        symbol="u_tau",
        value=res.friction_velocity,
        unit="m/s",
        sym_width=sym_width,
    )
    print_table_line(
        name="First Cell Height",
        symbol="ds",
        value=res.wall_spacing,
        unit="m",
        sym_width=sym_width,
    )
    print_table_line(
        name="Dimensionless Wall Dist",
        symbol="y+",
        value=res.y_plus,
        sym_width=sym_width,
    )
    print_line_split()


if __name__ == "__main__":
    main()
