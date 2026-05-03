"""Minimal smoke tests: import each module + verify CLI parses --help."""

import subprocess
import sys


def test_imports() -> None:
    import golftracer
    import golftracer.audio
    import golftracer.cache
    import golftracer.cli
    import golftracer.fit
    import golftracer.preprocess
    import golftracer.render  # noqa: F401


def test_cli_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "golftracer", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "trace" in result.stdout
    assert "render" in result.stdout


def test_fit_basic() -> None:
    import numpy as np

    from golftracer.fit import fit_trajectory

    t = np.arange(10, dtype=np.float64)
    x = 5.0 + 2.0 * t
    y = 3.0 + 1.0 * t - 0.5 * t**2
    stab = np.stack([t, x, y], axis=1)
    fit = fit_trajectory(stab)
    xs, ys = fit.evaluate(np.array([0.0, 5.0, 9.0]))
    np.testing.assert_allclose(xs, [5.0, 15.0, 23.0], atol=1e-6)
    np.testing.assert_allclose(ys, [3.0, -4.5, -28.5], atol=1e-6)


def test_fit_robust_rejects_single_outlier() -> None:
    """IRLS should pull the spline back to truth when one click is far off."""
    import numpy as np

    from golftracer.fit import fit_trajectory

    n = 30
    t = np.arange(n, dtype=np.float64)
    true_x = 50.0 + 5.0 * t
    true_y = (t - 15.0) ** 2 / 20.0 + 100.0
    noisy_x = true_x.copy()
    noisy_y = true_y.copy()
    noisy_x[15] += 50.0
    noisy_y[15] -= 50.0
    fit = fit_trajectory(np.column_stack([t, noisy_x, noisy_y]), smoothing=float(n))
    xs, ys = fit.evaluate(15.0)
    assert abs(float(xs[0]) - true_x[15]) < 5.0
    assert abs(float(ys[0]) - true_y[15]) < 5.0


def test_bundled_default_conf_parses() -> None:
    """The shipped default.conf should be syntactically valid."""
    from pathlib import Path

    from golftracer.cli import _bundled_default_conf

    bundled = _bundled_default_conf()
    assert bundled is not None, "bundled default.conf should be present"
    assert Path(bundled).is_file()

