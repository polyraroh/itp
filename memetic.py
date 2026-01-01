from threading import local
from genetic import genetic_algorithm_alg4, mutate
from local_search import local_search_alg_2
from itp_util import compute_scenario
import numpy as np

def memetic_mutation(a, data, unbalanced=False, local_search_probability=0.7, original_mutate_probability=1, all_neighbors_probability=0.5, C=None):
    """
    A mutation procedure for the memetic algorithm.
    It applies local search to the individual after mutation.
    """
    lp_count = 0
    if C is None:
        raise ValueError("Cost matrix C must be provided for memetic mutation.")

    if original_mutate_probability > np.random.rand():
        mutated_a, lp_count = mutate(a, data, unbalanced)
    else:
        mutated_a = a.copy()

    sl, su, dl, du = data
    m = len(sl)
    n = len(dl)

    # Compute scenario for mutated individual
    s, d = compute_scenario(mutated_a, data)

    if sum(s) == sum(d):
        pass
    else:
        if not unbalanced:
            raise ValueError("Balanced scenario expected, but got unbalanced.")

    # Apply local search to the mutated scenario
    if local_search_probability > np.random.rand():
        if all_neighbors_probability > np.random.rand():
            all_neighbors = True
        else:
            all_neighbors = False
        local_search_result = local_search_alg_2(sl, su, dl, du, C, all_neighbors=all_neighbors,
                                    initial='given', initial_scenario=mutated_a, print_output=False)
        mutated_a = local_search_result[1]
        lp_count += local_search_result[4]  # Return the improved individual

    return mutated_a, lp_count


def memetic_algorithm_alg_5(sl, su, dl, du, C, sig="", original_mutate_probability=1, local_search_probability=0.7, all_neighbors_probability=0.5,**kwargs):
    """
    A memetic algorithm that combines a genetic algorithm with local search.
    """
    # Initialize population using genetic algorithm
    result = genetic_algorithm_alg4(sl, su, dl, du, C, sig, mutation_procedure=memetic_mutation, mutation_args={'original_mutate_probability': original_mutate_probability, 'local_search_probability': local_search_probability, 'all_neighbors_probability': all_neighbors_probability, 'C': C}, **kwargs)

    # Apply local search to each individual in the population
    return result
