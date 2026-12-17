"""Dense GP regression on one-dimensional Mountain Car root actions."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def defaults(x, model):
    # h is the distance at which correlation reaches 0.5.
    if model == "rbf":
        return 2.71 * np.sqrt(2 * np.log(2)) * (x.std() or 1.), .899 / .054
    if model == "matern":
        return .700155733702447, 1.4305853855301027
    raise ValueError(model)


def kernel(x, y, h, model, gradient=False):
    d = np.abs(x[:, None] - y) / h
    if model == "rbf":
        u = np.log(2) * d**2
        k = np.exp(-u)
        return (k, 2 * u * k) if gradient else k
    u = 2.3302561921560074 * d
    decay = np.exp(-u)
    k = (1 + u + u**2 / 3) * decay
    return (k, u**2 * (1 + u) * decay / 3) if gradient else k


def noise(n, model, ratio):
    if model == "rbf":
        return np.full(n.shape, ratio, dtype=float)
    return ratio * (.1 + 3.6 / n)


def predict(x, y, n, grid, model, params=None):
    """Columns of y may hold several sets of labels for one fixed design."""
    h, ratio = defaults(x, model) if params is None else params
    system = kernel(x, x, h, model) + np.diag(noise(n, model, ratio))
    offset = y.mean(axis=0)
    alpha = cho_solve(cho_factor(system), y - offset)
    return offset + kernel(grid, x, h, model) @ alpha


def refit(x, y, n, grid, model, reference):
    """Diagnostic only. Minimize log centered RMSE using privileged reference values."""
    start = defaults(x, model)
    if np.ptp(y) == 0:
        return start

    def objective(theta):
        h, ratio = np.exp(theta)
        k, dk = kernel(x, x, h, model, True)
        cross, dcross = kernel(grid, x, h, model, True)
        diag = noise(n, model, ratio)
        factor = cho_factor(k + np.diag(diag))
        alpha = cho_solve(factor, y - y.mean())
        e = cross @ alpha - reference
        e -= e.mean()
        ss = max(e @ e, np.finfo(float).tiny)
        adj = cho_solve(factor, cross.T @ e)
        grad = [e @ (dcross @ alpha) - adj @ (dk @ alpha), -adj @ (diag * alpha)]
        return .5 * np.log(ss / len(e)), np.array(grad) / ss

    for tol in (1e-7, 1e-6):
        result = minimize(objective, np.log(start), jac=True, method="L-BFGS-B",
                          bounds=np.log([[.03, 3.], [.01, 50.]]),
                          options=dict(maxiter=100, maxls=40, gtol=tol, ftol=1e-12))
        if result.success:
            return np.exp(result.x)
    raise ArithmeticError(result.message)
