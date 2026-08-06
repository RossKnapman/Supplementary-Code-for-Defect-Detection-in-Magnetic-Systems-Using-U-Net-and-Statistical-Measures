import torch
import warnings


def calculate_contingency_table(Y, X, n_bins, device='cpu'):
    '''
    Calculates the contingency table of the form:

    |                 | Starts at state A | Starts at state B | ...
    | Ends at state A |                   |                   |
    | Ends at state B |                   |                   |
    | ...             |                   |                   |
    
    for each sequence.

    Args:
        Y (torch.Tensor): Tensor of 'consecutive' states such that Y(t) = X(t+1)
            of shape (batch_size, N) where batch_size is the number of pixels
            (e.g. if an array of size 64 x 64 is to be processed, it would be 4096)
            and N is the length of the sequence.
        X (torch.Tensor): Array of 'initial' states of the same form as Y.
        n_bins (int): Number of unique states.
        device (str, optional): Device for contingency-table calculation. GPU
            acceleration is supported for this step; subsequent latent-measure
            calculations are evaluated on CPU.

    Returns:
        torch.Tensor: The contingency tables of shape (batch_size, n, n) where n
            is the number of discrete states a given pixel can take.

    '''

    try:

        # Move tensors to GPU if needed
        Y = Y.to(device)
        X = X.to(device)

        # Get unique states across the dataset
        unique_X, X_indices = torch.unique(X, sorted=True, return_inverse=True)
        unique_Y, Y_indices = torch.unique(Y, sorted=True, return_inverse=True)
        
        num_X_states = unique_X.shape[0]
        num_Y_states = unique_Y.shape[0]

        # Ensure that the number of unique states of the contingency table is n_bins
        if num_X_states != n_bins or num_Y_states != n_bins:
            warnings.warn(
                f"Expected {n_bins} bins, but got {num_X_states} unique states for X and {num_Y_states} unique states for Y. "
                "Proceeding with zero-padded contingency; missing states are treated as absent."
            )

        # Nx*Ny = number of spatial positions (batch size)
        num_pixels = X.shape[0]

        # Create an empty contingency table of shape (Nx*Ny, n_bins, n_bins)
        contingency_tables = torch.zeros((num_pixels, n_bins, n_bins), device=device)

        # Use scatter_add_ to efficiently count occurrences
        contingency_tables.index_put_((torch.arange(num_pixels, device=device)[:, None].expand(-1, X.shape[1]),
                                    Y_indices, X_indices),
                                    torch.ones_like(X, dtype=torch.float32), 
                                    accumulate=True)

        contingency_tables = contingency_tables.to('cpu')

        return contingency_tables

    except torch.OutOfMemoryError as e:
        print(f"Computation on {device} failed with error, most likely due to not \
enough VRAM. Falling back to CPU.\n\nThe error raised was:\n\n{e}\n")
        return calculate_contingency_table(Y, X, n_bins, device='cpu')


def calculate_transition_matrices(contingency_tables, algorithm='dbmr', **kwargs):
    '''
    Calculates the latent entropies S_K for each K ∈ {1, 2, ..., n}, where n is
        the total number of states (e.g. 2 for an Ising model).

    Args:
        contingency_tables (torch.Tensor): The contingency table created from the
            sequence of shape (batch_size, n, n).
        algorithm (str, optional): The algorithm used to estimate each S_K for 1 < K < n.
        **kwargs: Optional parameters:
            - epsilon (float): Small number for numerical stability in DBMR algorithm.
            - dbmr_threshold (float): Convergence threshold for DBMR algorithm (default: 1e-6).
            - dbmr_max_iterations (int): Maximum number of iterations in DBMR algorithm (default: 10000).

    Returns:
        torch.Tensor: Array of transmission matrices Λ_K of shape (batch_size, n, n, n), corresponding to
            number of pixels, Λ_K for K between 1 and n, and each being an n × n matrix.

    '''

    # Small number to avoid divergences
    EPSILON = kwargs.get('epsilon', 1e-16)
    EPSILON = torch.tensor(EPSILON,  dtype=torch.float32)
    
    # Number of unique states (assume square contingency table: (n, n))
    batch_size, n, _ = contingency_tables.shape
    
    # Array of transition matrices over pixels, for K from 1 to n, each of the shape (n, n)
    Lambda_K_arrays = torch.zeros((batch_size, n, n, n), dtype=torch.float32)
    
    # We deal with the Bernoulli (K=1) and Markov (K=n) cases explicitly,
    # which can be directly calculated from the contingency table


    # Bernoulli Case K=1
    # ------------------

    # Based on total number of times each state appears, regardless of the intitial state
    # E.g. if the unnormalised contingency table is

    # |                 | Starts at state A | Starts at state B | ...
    # | Ends at state A | 1                 | 2                 |
    # | Ends at state B | 3                 | 4                 |
    
    # you have probabilities = [ (1+2)/(1+2+3+4), (3+4)/(1+2+3+4) ]^T = [0.3, 0.7]^T
    # from which Λ_1 is then
    # 0.3 0.3
    # 0.7 0.7
    
    contingency_tables_norm = contingency_tables / contingency_tables.sum(dim=(1, 2), keepdim=True)
    probabilities = torch.sum(contingency_tables_norm, dim=2)
    Lambda_1 = probabilities[:, :, None].expand(-1, -1, n)  # Expand into (batch_size, n, n)
    Lambda_K_arrays[:, 0, :, :] = Lambda_1


    # Markov Case K=n
    # ---------------
    
    # Each state depends entirely on the previous state
    # For the same contingency table as in the above example with the Bernoulli case,
    # Λ_2 is then
    # 1/(1+3) 2/(2+4)
    # 3/(1+3) 4/(2+4)
    
    Lambda_n = contingency_tables / torch.sum(contingency_tables, dim=1, keepdim=True)  # Normalize along columns
    Lambda_n = torch.nan_to_num(Lambda_n)  # Deal with case where some columns are all zero by replacing NaNs with 0
    Lambda_K_arrays[:, n-1, :, :] = Lambda_n


    # 1 < K < n Case
    # --------------

    # This is the intermediate regime between the two extreme cases, and the relation matrices Λ_K cannot
    # be calculated directly from the contingency table
    # An algorithm such as DBMR, PLSA is required in this case

    
    if algorithm.lower() == 'dbmr':

        THRESHOLD      = kwargs.get('dbmr_threshold', 1e-6)
        MAX_ITERATIONS = kwargs.get('dbmr_max_iterations', 10000)

        for K in range(2, n):

            # Initialize λ_K (batch_size, n, K)
            lambda_K = torch.rand(batch_size, n, K)
            lambda_K /= torch.sum(lambda_K, dim=1, keepdim=True)  # Constraint that each column sums to 1

            k_star = torch.argmax(torch.sum(contingency_tables @ torch.log(lambda_K), dim=1), dim=1)
            gamma_K = torch.full((batch_size, K, n), EPSILON)
            gamma_K[torch.arange(batch_size), k_star, :] = 1.  # Assign k_star rows to 1

            iteration = 0
            S_K = torch.zeros(batch_size)
            delta_S_K = torch.ones(batch_size)
            
            while torch.any(delta_S_K > THRESHOLD) and iteration < MAX_ITERATIONS:
                
                numerator = contingency_tables @ gamma_K.transpose(1, 2)  # (batch_size, n, K)
                denominator = torch.sum(numerator, dim=1, keepdim=True)  # (batch_size, 1, K)

                lambda_K = numerator / denominator

                k_star = torch.argmax(torch.sum(contingency_tables @ torch.log(torch.maximum(EPSILON, lambda_K)), dim=1), dim=1)
                gamma_K = torch.full((batch_size, K, n), EPSILON)
                gamma_K[torch.arange(batch_size), k_star, :] = 1.

                S_K_prev = S_K.clone()
                S_K = -torch.sum((contingency_tables @ gamma_K.transpose(1, 2)) * torch.log(torch.maximum(EPSILON, lambda_K)), dim=(1, 2))
                delta_S_K = torch.abs(S_K - S_K_prev)

                iteration += 1
                
            Lambda_K_arrays[:, K-1, :, :] = lambda_K @ gamma_K
        
    else:
        raise ValueError('Argument "algorithm" must be dbmr (others not yet implemented)')
        
    return Lambda_K_arrays


def calculate_posterior_probabilities(log_likelihood_arrays, sequence_length, method='akaike'):
    '''
    Calculates the posterior probabilities p_K for each K ∈ {1, 2, ..., n}, where n is the total number of states (e.g. 2 for an Ising model).

    Args:
        log_likelihood_arrays (torch.Tensor): Array of batch_size (number of pixels) arrays
            of log likelihoods.
        sequence_length (int): Total number of elements in the sequence being
            calculated (e.g. 100 for data from a simulation where 100 frames
            are output), corresponds to N in the Horenko manuscript.
        method (str, optional): The method used to determine the probabilities
            (e.g. 'akaike' for Akaike information criterion).

    Returns:
        torch.Tensor: Array of posterior probabilities, same shape as S_K_arrays input.

    '''

    n = log_likelihood_arrays.shape[1]
    K_array = torch.arange(1, n + 1, dtype=torch.float32).unsqueeze(0)  # Shape: (1, n)
    
    if method.lower() == 'akaike':

        V_K_array = (n - 1) * K_array + n * (K_array - 1)
        AIC_K_array = -2*log_likelihood_arrays + 2*V_K_array + V_K_array * (V_K_array + 1) / (sequence_length - V_K_array - 1)

        AIC_min = torch.min(AIC_K_array, dim=1, keepdim=True)[0]  # Min AIC per batch (shape: (batch_size, 1))
        p_K_arrays = torch.exp(-0.5*(AIC_K_array - AIC_min))

        # Normalise probabilities so they sum to 1
        p_K_arrays /= torch.sum(p_K_arrays, dim=1, keepdim=True)

        return p_K_arrays

    else:
        raise ValueError('Argument "method" must be akaike (others not yet implemented)')
