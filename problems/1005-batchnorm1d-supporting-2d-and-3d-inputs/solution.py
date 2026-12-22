import numpy as np

def batchnorm1d(x, gamma, beta, running_mean, running_var, training=True, momentum=0.1, eps=1e-5):
    """
    BatchNorm1d supporting 2D (N, C) and 3D (N, L, C) inputs.

    Returns a dict with keys 'out', 'running_mean', 'running_var'.
    """
    if len(x.shape) == 2:
        dim = 0
    elif len(x.shape) == 3:
        dim = (0,1)

    if training == False:
        x_hat = (x - running_mean) / np.sqrt(running_var + eps)
        out = gamma * x_hat + beta
    else:
        mu = np.mean(x, axis=dim)
        var = np.var(x, axis=dim, ddof=0)

        x_hat = (x - mu) / np.sqrt(var + eps)
        out = gamma * x_hat + beta
        running_mean = running_mean * (1 - momentum) + mu * momentum
        running_var = running_var * (1- momentum) + var * momentum

    return {
        'out': out,
        'running_mean': running_mean,
        'running_var': running_var
    }
