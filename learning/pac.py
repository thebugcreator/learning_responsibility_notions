import math, argparse
import learning.vc as vc

def pac_finite_sample_complexity(epsilon: float, delta: float, hypothesis_space_size: int) -> int:
    """
    Calculates the sample complexity for a finite hypothesis space.
    
    Args:
        epsilon: The maximum allowed error rate (e.g., 0.05 for 5% error).
        delta: The probability of failure (e.g., 0.01 for 99% confidence).
        hypothesis_space_size: The total number of possible hypotheses |H|.
        
    Returns:
        The minimum number of samples (m) required.
    """
    if hypothesis_space_size <= 0:
        raise ValueError("Hypothesis space size must be strictly positive.")
    
    m = (1 / epsilon) * (math.log(hypothesis_space_size) + math.log(1 / delta))
    return math.ceil(m)


def pac_boolean_functions_sample_complexity(n_variables: int, epsilon: float, delta: float) -> int:
    """
    Calculates the sample complexity for the exact space of all boolean 
    functions over n variables. |H| = 2^(2^n).
    This avoids math overflow errors for large n_variables by computing 
    the log directly: ln(2^(2^n)) = 2^n * ln(2).
    """
    ln_H = (2 ** n_variables) * math.log(2)
    m = (1 / epsilon) * (ln_H + math.log(1 / delta))
    return math.ceil(m)


def pac_vc_sample_complexity(epsilon: float, delta: float, vc_dimension: int, constant: float = 1.0) -> int:
    """
    Calculates the sample complexity using VC dimension (tight bound approximation).
    Based on the Theta((d + ln(1/delta)) / epsilon) formulation.
    
    Args:
        epsilon: The maximum allowed error rate.
        delta: The probability of failure.
        vc_dimension: The Vapnik-Chervonenkis dimension of the model.
        constant: The hidden constant factor C (default 1.0 for estimation).
        
    Returns:
        The minimum number of samples (m) required.
    """
    if vc_dimension <= 0:
        raise ValueError("VC dimension must be strictly positive.")
        
    m = constant * ((vc_dimension + math.log(1 / delta)) / epsilon)
    return math.ceil(m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("n_params", type=int, default=0, help="")
    parser.add_argument("n_layers", type=int, default=1, help="")
    parser.add_argument("--activation", type=str, default="relu", help="")
    parser.add_argument("--epsilon", type=float, default=0.05, help="")
    parser.add_argument("--delta", type=float, default=0.01, help="")
    args = parser.parse_args()
    arg_n_params    = args.n_params
    arg_n_layers    = args.n_layers
    arg_activation  = args.activation
    arg_epsilon     = args.epsilon
    arg_delta       = args.delta
    vc_dims = vc.estimate_vc_dimension(
        n_params    = arg_n_params,
        depth       = arg_n_layers,
        activation  = arg_activation,
    )
    samples_boolean = pac_vc_sample_complexity(arg_epsilon, arg_delta, vc_dimension=int(vc_dims["lower_proxy"]))
    print(f"Samples needed for the functions: {samples_boolean}")