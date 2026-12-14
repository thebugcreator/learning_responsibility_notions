import math, argparse
from typing import Literal, Dict

def estimate_vc_dimension(
    n_params: int,
    depth: int,
    activation: Literal["relu", "threshold", "piecewise_polynomial"] = "relu",
    log_base: float = math.e,
) -> Dict[str, float]:
    """
    Estimate VC-dimension scaling bounds for a feed-forward neural network.

    Parameters
    ----------
    n_params : int
        Number of trainable parameters (weights + biases).
    depth : int
        Number of dense/hidden layers, or more generally the network depth L.
    activation : {"relu", "threshold", "piecewise_polynomial"}
        Activation-family assumption used for the estimate.
    log_base : float
        Base used in the logarithm for the reported bound.

    Returns
    -------
    dict
        Dictionary with asymptotic-style lower/upper proxy estimates.
    """
    if n_params <= 0:
        raise ValueError("n_params must be positive.")
    if depth <= 0:
        raise ValueError("depth must be positive.")
    if log_base <= 0 or log_base == 1:
        raise ValueError("log_base must be positive and not equal to 1.")

    logW = math.log(n_params) / math.log(log_base)

    if activation == "relu":
        # Proxy based on nearly-tight piecewise-linear bounds: ~ W * L * log(W)
        lower_proxy = n_params * depth * max(logW - math.log(depth) / math.log(log_base), 1.0)
        upper_proxy = n_params * depth * max(logW, 1.0)
        order = "Theta~(W * L) with logarithmic factors; practical proxy ~ W * L * log(W)"
    elif activation == "threshold":
        # Classical threshold-unit style proxy: ~ O(W)
        lower_proxy = n_params
        upper_proxy = n_params * max(logW, 1.0)
        order = "Theta~(W) up to logarithmic factors"
    elif activation == "piecewise_polynomial":
        # Common asymptotic proxy: ~ O(W * L^2 * log(W))
        lower_proxy = n_params * depth
        upper_proxy = n_params * (depth ** 2) * max(logW, 1.0)
        order = "Upper-bound-style proxy ~ W * L^2 * log(W)"
    else:
        raise ValueError("Unsupported activation type.")

    return {
        "n_params": n_params,
        "depth": depth,
        "activation": activation,
        "log_base": log_base,
        "lower_proxy": lower_proxy,
        "upper_proxy": upper_proxy,
        "recommended_estimate": upper_proxy if activation == "relu" else upper_proxy,
        "order": order,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("n_params", type=int, default=0, help="")
    parser.add_argument("n_layers", type=int, default=0, help="")
    parser.add_argument("--activation", type=str, default="relu", help="")
    args = parser.parse_args()
    arg_n_params    = args.n_params
    arg_n_layers    = args.n_layers
    arg_activation   = args.activation
    result = estimate_vc_dimension(
        n_params=arg_n_params,
        depth=arg_n_layers,
        activation=arg_activation,
    )
    for k, v in result.items():
        print(f"{k}: \t{v}")