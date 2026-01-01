import time
import numpy as np
import random
from itp_util import optimize_TP, generate_random_scenario, compute_scenario, make_feasible


def crossover(a, b):
    assert len(a) == len(b)
    n = len(a)
    c = np.zeros(n)
    frees = []
    zeroes = []
    for i in range(n):
        if a[i] == 0:
            frees.append(i)
        if b[i] == 0:
            frees.append(i)
        if np.random.rand() < 0.5:
            c[i] = a[i]
        else:
            c[i] = b[i]
        if c[i] == 0:
            zeroes.append(i)
    if len(zeroes) == 0:
        assert len(frees) == 2
        c[frees[np.random.randint(2)]] = 0
    elif len(zeroes) == 2:
        i = zeroes[np.random.randint(2)]
        c[i] = a[i] + b[i]
    return c


def mutate(a, data, unbalanced=False):
    sl, su, dl, du = data
    m = len(sl)
    n = len(dl)
    a = a.copy()
    free_index = -1
    for index in range(m+n):
        if a[index] == 0:
            free_index = index
            break
    perm = np.random.permutation(m+n)
    if unbalanced:
        i = 0
        while perm[i] == free_index:
            i += 1
        a[perm[i]] *= -1
        return a, 0
    else:
        s, d = compute_scenario(a, data)
        avals = np.zeros(m+n)
        avals[:m] = s
        avals[m:] = d
        al = np.zeros(m + n)
        al[:m] = sl
        al[m:] = dl
        au = np.zeros(m + n)
        au[:m] = su
        au[m:] = du
        SU = sum(su)
        SL = sum(sl)
        DU = sum(du)
        DL = sum(dl)

        diffs = {
            -1: avals[free_index] - al[free_index],   # fix down
             1: au[free_index] - avals[free_index],   # fix up
        }

        if diffs[-1] == 0 and diffs[1] == 0:
            free_fix_up_available = True
            free_fix_down_available = True
        elif diffs[-1] == 0:
            free_fix_up_available = True
            free_fix_down_available = False
        elif diffs[1] == 0:
            free_fix_up_available = False
            free_fix_down_available = True
        else:
            free_fix_up_available = True
            free_fix_down_available = True

        if free_index < m:
            if not (SL <= DU and SU - su[free_index] + sl[free_index] >= DL):
                free_fix_down_available = False
            if not (SU >= DL and SL - sl[free_index] + su[free_index] <= DU):
                free_fix_up_available = False
        else:
            if not (SU >= DL and SL <= DU - du[free_index - m] + dl[free_index - m]):
                free_fix_down_available = False
            if not (SL <= DU and SU >= DL - dl[free_index - m] + du[free_index - m]):
                free_fix_up_available = False

        if free_fix_down_available:
            if free_fix_up_available:
                sign = 1 if np.random.rand() < 0.5 else -1
            else:
                sign = -1
        else:
            if free_fix_up_available:
                sign = 1
            else:
                i = 0
                while True:
                    if perm[i] == free_index:
                        i += 1
                        continue
                    index = perm[i]
                    a[index] *= -1
                    snew, dnew = compute_scenario(a, data)
                    if sum(snew) == sum(dnew):
                        return a,0
                    else:
                        a[index] *= -1

                    if i == m + n - 1:
                        break
                    i += 1

                return a,0

        if sign == 1:
            a[free_index] = 1
        else:
            a[free_index] = -1

        i = 0
        while True:
            if perm[i] == free_index:
                i += 1
                continue

            index = perm[i]

            if sign*(1 if free_index < m else -1) == a[index]*(1 if index < m else -1):  # check if the direction of changing the old free index corresponds to the bound of the current interval
                range_index = au[index] - al[index]

                if diffs[sign] > range_index:
                    diffs[sign] -= range_index
                    a[index] *= -1
                else:
                    a[index] = 0

                    # validation
                    snew, dnew = compute_scenario(a, data)
                    if sum(snew) == sum(dnew):
                        return a,0
                    else:
                        raise ValueError("Mutation produces unbalanced scenario while balanced was intended")

            if i == m + n - 1:
                raise ValueError("Mutation failed to produce feasible balanced scenario.")
            i += 1

    print("not reached")
    return a,0





def evaluate(a, C, data, make_feasible_function, s=None, d=None):
    if s is None or d is None:
        s, d = compute_scenario(a, data)
    if sum(s) == sum(d):
        unbalanced = False
    else:
        unbalanced = True
    if sum(s) < sum(d):
        # infeasible
        anew, s, d = make_feasible_function(a, C, data)

    status, objval, x = optimize_TP(C, s, d)
    if status != 2:
        raise ValueError("Optimizing TP failed.")

    return [objval, a, unbalanced, s, d]


def genetic_algorithm_alg4(sl, su, dl, du, C, sig="",
                           ratio_of_balanced=0.85,
                           unbalanced_probability=0.5,
                           population_size=100,
                           mutation_probability_balanced=0.1,
                           mutation_probability_unbalanced=0.5,
                           crossover_probability=0.5,
                           max_generations=1000,
                           max_generations_without_improvement=50,
                           selection_strategy="linear_shift",
                           shifting_strategy="no_shift",
                           best_to_worst_ratio_for_shift=25,
                           preserve_ratio_of_balanced=False,
                           dealing_with_infeasible="retain_and_evaluate",
                           make_feasible_function=make_feasible,
                           numpy_random_seed=None,
                           preserve_best_strategy="fixed_number",
                           preserve_best_number=1,
                           preserve_best_ratio=0.0,
                           mutate_identical_individuals_strategy="follow_preserve_best",
                           mutate_identical_individuals_threshold=1,
                           tournament_size=3,
                           tournament_random_seed=None,
                           mutation_procedure=mutate,
                           mutation_args={},
                           timestamp_generation=True,
                           ):
    """
    `shifting_strategy`:    "no_shift" -- normalized_fitness is fitness/total_fitness
                            "shift_by_min" -- normalized_fitness is (fitness-min_fitness)/(total_fitness - n*min_fitness)
                            "shift_to_constant_best/worst" -- normalized_fitness is (fitness-shift)/(total_fitness - n*shift)
                                                                where shift is calculated such that
                                                                best_normalized_fitness/worst_normalized_fitness is `best_to_worst_ratio_for_shift`
    `selection_strategy`:   "linear_shift" -- wheel-based selection up to the population size.
                            "ratio_threshold_after_shift" -- select scenarios with normalized_fitness > random number.
                            "tournament" -- select scenarios by tournament selection, size of tournament is `tournament_size`.
    `dealing_with_infeasible`:  "retain_and_evaluate" -- use the specified `make_feasible_function` to evaluate.
                                "make_feasible" -- when generating unbalanced scenarios, if it is infeasible, adjust supplies and demands to make it feasible.
                                "reject" -- when generating unbalanced scenarios, if it is infeasible, discard and generate a new one.
    `make_feasible_function`:   function to make a scenario feasible by adjusting supplies and demands,
    `preserve_best_strategy`:   "none" -- do not preserve best scenarios.
                                "fixed_number" -- preserve `preserve_best_number` best scenarios each generation.
                                "fixed_ratio" -- preserve `preserve_best_ratio` best scenarios each generation.
    `mutate_identical_individuals_strategy`:    "none" -- do not specially treat identical individuals.
                                                "follow_preserve_best" -- mutate identical individuals only if they would not be preserved by the preserve best strategy.
                                                "fixed_threshold" -- mutate identical individuals only if their number exceeds `mutate_identical_individuals_threshold`.



    """
    global_start = time.time()
    stats = {}
    stats['mutation_identical_balanced'] = 0
    stats['mutation_identical_unbalanced'] = 0
    stats['mutation_random_balanced'] = 0
    stats['mutation_random_unbalanced'] = 0
    stats['crossovers'] = 0
    stats['evaluations'] = 0
    stats['generations'] = {}


    if preserve_ratio_of_balanced:
        print("Preserving ratio of balanced scenarios is not implemented. Setting preserve_ratio_of_balanced = False.")
        preserve_ratio_of_balanced = False

    data = (sl, su, dl, du)

    if numpy_random_seed is not None:
        np.random.seed(numpy_random_seed)
    if tournament_random_seed is not None:
        random.seed(tournament_random_seed)

    # initial population
    Q = [[], []]

    balanced_number = int(ratio_of_balanced * population_size)
    for i in range(balanced_number):
        a = generate_random_scenario(sl, su, dl, du, unbalanced=False, unbalanced_probability=unbalanced_probability)
        Q[0].append(a)
    for i in range(population_size - balanced_number):
        a = generate_random_scenario(sl, su, dl, du, unbalanced=True, unbalanced_probability=unbalanced_probability)
        Q[1].append(a)

    best_value = -np.inf
    best_a = None
    best_sd = None

    not_improved = 0

    generation_number = -1
    total_lps = 0
    total_improvements = 0

    for generation_number in range(max_generations):
        if timestamp_generation:
            start_time = time.time()

        # print(generation_number, best_value, len(Q[0]), len(Q[1]), not_improved)

        R = Q[0] + Q[1]

        # prepare for evaluation of population
        P = []
        total_objval = 0
        min_objval = np.inf
        max_objval = -np.inf

        # add initial population for evaluation
        for a in R:
            P.append(evaluate(a, C, data, make_feasible_function))

        # crossover
        size = len(R)
        perm = np.random.permutation(range(size))
        for i, j in zip(perm[:size // 2], perm[size // 2:2 * (size // 2)]):
            if np.random.rand() < crossover_probability:
                newa = crossover(R[i], R[j])
                stats['crossovers'] += 1
                s, d = compute_scenario(newa, data)
                if sum(s) < sum(d):
                    if dealing_with_infeasible == "make_feasible":
                        newa, s, d = make_feasible_function(newa, s, d, data)
                    elif dealing_with_infeasible == "reject":
                        continue
                    elif dealing_with_infeasible == "retain_and_evaluate":
                        pass
                    else:
                        raise NotImplementedError(f"Dealing with infeasible strategy {dealing_with_infeasible} not implemented.")

                # maintain balanced and unbalanced populations
                if sum(s) == sum(d):
                    Q[0].append(newa)
                else:
                    Q[1].append(newa)

        # compute number of the best individuals to preserve
        if preserve_best_strategy == "fixed_number":
            to_preserve = preserve_best_number
        elif preserve_best_strategy == "fixed_ratio":
            to_preserve = int(np.ceil(preserve_best_ratio * population_size))
        elif preserve_best_strategy == "none":
            to_preserve = 0
        else:
            raise NotImplementedError(f"Preserve best strategy {preserve_best_strategy} not implemented.")

        # mutation
        if mutate_identical_individuals_strategy == "none":
            mutation_ignore_window = np.inf
        elif mutate_identical_individuals_strategy == "follow_preserve_best":
            mutation_ignore_window = to_preserve
        elif mutate_identical_individuals_strategy == "fixed_threshold":
            mutation_ignore_window = mutate_identical_individuals_threshold
        else:
            raise NotImplementedError(f"Mutate identical individuals strategy {mutate_identical_individuals_strategy} not implemented.")
        Q[0].sort(key=lambda a: tuple(a))
        Q[1].sort(key=lambda a: tuple(a))

        q1 = len(Q[0])
        q2 = len(Q[1])
        lp_s = 0
        for i, a in enumerate(Q[0]):
            if mutation_ignore_window != np.inf:
                if i < q1-mutation_ignore_window and all(Q[0][i] == Q[0][i+mutation_ignore_window]):
                    Q[0][i], lp_s = mutation_procedure(a, data, unbalanced=False, **mutation_args)
                    stats['mutation_identical_balanced'] += 1
                    continue
            if np.random.rand() < mutation_probability_balanced:
                Q[0][i], lp_s = mutation_procedure(a, data, unbalanced=False, **mutation_args)
                stats['mutation_random_balanced'] += 1
        for i, a in enumerate(Q[1]):
            if mutation_ignore_window != np.inf:
                if i < q2-mutation_ignore_window and all(Q[1][i] == Q[1][i+mutation_ignore_window]):
                    Q[1][i], lp_s = mutation_procedure(a, data, unbalanced=True, **mutation_args)
                    stats['mutation_identical_unbalanced'] += 1
                    continue
            if np.random.rand() < mutation_probability_unbalanced:
                Q[1][i], lp_s = mutation_procedure(a, data, unbalanced=True, **mutation_args)
                stats['mutation_random_unbalanced'] += 1

        P = []

        for a in Q[0] + Q[1]:
            P.append(evaluate(a, C, data, make_feasible_function))
            stats['evaluations'] += 1
            lp_s += 1

        total_lps += lp_s

        # evaluate population
        for objval, a, unbalanced, s, d in P:
            total_objval = total_objval + objval
            if objval < min_objval:
                min_objval = objval
            if objval > max_objval:
                max_objval = objval
            if objval > best_value:
                best_found_time = time.time() - global_start
                best_value = objval
                best_a = a
                best_sd = (s, d)
                not_improved = -1
                total_improvements += 1

        # check stopping criterion
        not_improved += 1
        if not_improved > max_generations_without_improvement:
            break

        generation = {}
        stats['generations'][generation_number] = generation

        generation['best_value'] = best_value
        generation['not_impr'] = not_improved
        generation['#_indiv'] = len(P)
        generation['#_balanced'] = len(Q[0])
        generation['#_unbalanced'] = len(Q[1])
        generation['best_b'] = max([item[0] for item in P if not item[2]], default=None)
        generation['best_u'] = max([item[0] for item in P if item[2]], default=None)
        generation['worst_b'] = min([item[0] for item in P if not item[2]], default=None)
        generation['worst_u'] = min([item[0] for item in P if item[2]], default=None)
        generation['#_distinct_indiv'] = len(set([tuple(item[1]) for item in P]))
        generation['lps'] = lp_s

        generation_number += 1

        to_insert = population_size - to_preserve

        #print("\n".join([str(item[0])+str(item[3])+str(item[4])+str(item[1]) for item in P]))

        P.sort(key=lambda x: x[0], reverse=True)

        Q = [[], []]
        for i in range(to_preserve):
            objval, a, unbalanced, s, d = P[i]
            total_objval -= objval
            Q[unbalanced].append(a)

        P = P[to_preserve:]

        # select new generation from P
        if selection_strategy == "linear_shift" or selection_strategy == "ratio_threshold_after_shift" or selection_strategy == "tournament":
            if shifting_strategy == "no_shift":
                shift = 0
            elif shifting_strategy == "shift_by_min":
                shift = min_objval
            elif shifting_strategy == "shift_to_constant_best/worst":
                shift = (best_to_worst_ratio_for_shift * min_objval - max_objval) / (best_to_worst_ratio_for_shift - 1)
            else:
                raise NotImplementedError(f"Shifting strategy {shifting_strategy} not implemented.")
            cummulative_fitness = 0
            for item in P:
                if total_objval - len(P) * shift == 0:
                    normalized_fitness = 1/len(P)
                else:
                    normalized_fitness = (item[0] - shift) / (total_objval - len(P) * shift)
                cummulative_fitness += normalized_fitness
                item.append(normalized_fitness)
                item.append(cummulative_fitness)

            if selection_strategy == "linear_shift":
                P.sort(key=lambda x: x[6])

                for i in range(to_insert):
                    r = np.random.rand()
                    start = 0
                    number = len(P)
                    while number > 1:
                        q = start + number // 2
                        if r <= P[q - 1][0]:
                            number = q - start
                        elif r > P[q][0]:
                            number = number - (q + 1 - start)
                            start = q + 1
                        else:
                            start = q
                            number = 1
                    Q[P[start][2]].append(P[start][1])

            elif selection_strategy == "ratio_threshold_after_shift":
                for objval, a, unbalanced, s, d, normalized_fitness, cummulative_fitness in P:
                    if np.random.rand() < to_insert * normalized_fitness:
                        Q[unbalanced].append(a)

            elif selection_strategy == "tournament":
                for _ in range(to_insert):
                    tournament = random.sample(P, tournament_size)
                    best = -np.inf
                    winner = tournament[0]
                    for item in tournament[1:]:
                        if item[0] > best:
                            best = item[0]
                            winner = item
                    assert winner is not None
                    Q[winner[2]].append(winner[1])

        else:
            raise NotImplementedError(f"Selection strategy {selection_strategy} not implemented.")

        #generation['max_fitness'] = max([item[6] for item in P])
        #generation['min_fitness'] = min([item[6] for item in P])
        if timestamp_generation:
            generation['time'] = time.time() - start_time
            generation['total_time'] = time.time() - global_start
        print(generation)

    #verification:
    s, d = compute_scenario(best_a, data)
    if sum(s) < sum(d):
        raise ValueError("Sum of s is less than sum of d.")
    #if any(s != best_sd[0]) or any(d != best_sd[1]):
    #    raise ValueError("Best scenario verification failed.")
    status, objval, x = optimize_TP(C, best_sd[0], best_sd[1])
    if status != 2:
        raise ValueError("Optimizing TP for best scenario failed.")
    if abs(objval - best_value) > 1e-6:
        raise ValueError("Best scenario objective value verification failed.")

    print(best_value, best_a, best_sd, generation_number, best_found_time, total_lps, total_improvements)
    for key, val in stats.items():
        if key != 'generations':
            print(key, val)
    return best_value, best_a, best_sd, generation_number, best_found_time, total_lps, total_improvements, stats['generations']



