import json
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve


def finite_difference_reference(n_per_axis: int = 161, *, test_points=None) -> dict[str, float]:
    """Second-order finite-difference reference on the two subdomains.

    The manufactured solution is used only as Dirichlet data on the external
    boundary and at x=0.5.  The interior is obtained from sparse linear solves.
    """
    alpha = (1000.0, 1.0)
    t0 = time.perf_counter()
    all_err = []
    all_exact = []
    grids = []
    for side, a in enumerate(alpha):
        x0, x1 = (0.0, 0.5) if side == 0 else (0.5, 1.0)
        x = np.linspace(x0, x1, n_per_axis)
        y = np.linspace(0.0, 1.0, n_per_axis)
        hx = x[1] - x[0]
        hy = y[1] - y[0]
        X, Y = np.meshgrid(x, y, indexing="ij")
        u_exact = np.sin(2 * np.pi * X) * (np.cos(2 * np.pi * Y) - 1.0) / a
        f = 4 * np.pi**2 * np.sin(2 * np.pi * X) * (2 * np.cos(2 * np.pi * Y) - 1.0)
        m = n_per_axis - 2
        # x and y have different spacings on the half-width subdomain.
        Lx = diags((-np.ones(m - 1) / hx**2, 2.0 * np.ones(m) / hx**2,
                    -np.ones(m - 1) / hx**2), (-1, 0, 1), shape=(m, m), format="csr")
        Ly = diags((-np.ones(m - 1) / hy**2, 2.0 * np.ones(m) / hy**2,
                    -np.ones(m - 1) / hy**2), (-1, 0, 1), shape=(m, m), format="csr")
        # Row-major flattening uses contiguous y-indexes inside each x-row.
        A = a * (kron(eye(m), Ly) + kron(Lx, eye(m)))
        # Add known Dirichlet boundary values block by block.  The explicit
        # construction avoids relying on sparse Kronecker storage order.
        rhs = f[1:-1, 1:-1].reshape(-1).copy()
        for i in range(m):
            for j in range(m):
                k = i * m + j
                if i == 0:
                    rhs[k] += a * u_exact[0, j + 1] / hx**2
                if i == m - 1:
                    rhs[k] += a * u_exact[-1, j + 1] / hx**2
                if j == 0:
                    rhs[k] += a * u_exact[i + 1, 0] / hy**2
                if j == m - 1:
                    rhs[k] += a * u_exact[i + 1, -1] / hy**2
        u_inner = spsolve(A, rhs).reshape(m, m)
        u_num = u_exact.copy()
        u_num[1:-1, 1:-1] = u_inner
        err = np.abs(u_num - u_exact)
        all_err.append(err.ravel())
        all_exact.append(u_exact.ravel())
        grids.append((x, y, u_num))
    e = np.concatenate(all_err)
    y = np.concatenate(all_exact)
    result = {
        "grid_per_subdomain": n_per_axis,
        "max_error": float(e.max()),
        "mean_error": float(e.mean()),
        "l2_error": float(np.linalg.norm(e) / np.linalg.norm(y)),
        "seconds": time.perf_counter() - t0,
    }
    if test_points is not None:
        xx, yy = test_points.T.astype(np.float64)
        left = xx < 0.5
        predicted = np.empty_like(xx)
        for mask, (x, y, u_num) in zip((left, ~left), grids):
            predicted[mask] = RegularGridInterpolator((x, y), u_num)(
                (xx[mask], yy[mask])
            )
        exact = np.sin(2 * np.pi * xx) * (np.cos(2 * np.pi * yy) - 1)
        exact /= np.where(left, *alpha)
        err = np.abs(predicted - exact)
        result.update(
            test_max_error=float(err.max()),
            test_mean_error=float(err.mean()),
            test_l2_error=float(np.linalg.norm(err) / np.linalg.norm(exact)),
        )
    return result


if __name__ == '__main__':
    axis = np.linspace(0, 1, 100)
    xx, yy = np.meshgrid(axis, axis, indexing='ij')
    points = np.column_stack((xx.ravel(), yy.ravel()))
    print(json.dumps([finite_difference_reference(n, test_points=points) for n in (81, 161, 321)], indent=2))
