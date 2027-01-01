# Copyright (c) 2022-2026 Jared Magnusson
# SPDX-License-Identifier: Apache-2.0

import pytest

from minuteman import cli_yplus


@pytest.mark.parametrize(
    "args",
    [
        [
            "wall-spacing",
            "1.0",
            "-u",
            "50.0",
            "-r",
            "1.225",
            "--mu",
            "1.7894e-5",
            "-l",
            "1.0",
        ],
        [
            "ds",
            "30.0",
            "--velocity",
            "50.0",
            "--rho",
            "1.225",
            "-m",
            "1.7894e-5",
            "--length",
            "1.0",
        ],
        [
            "y-plus",
            "7.44e-6",
            "-u",
            "50.0",
            "-r",
            "1.225",
            "--mu",
            "1.7894e-5",
            "-l",
            "1.0",
        ],
    ],
)
def test_main(args, capsys):
    cli_yplus.main(args)
    out = capsys.readouterr().out
    assert "Reynolds Number" in out
    assert "First Cell Height" in out
    assert "Dimensionless Wall Dist" in out
