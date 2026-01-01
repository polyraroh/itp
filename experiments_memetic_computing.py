from gurobipy import min_
from networkx import min_weight_matching
import instances
from quasi_extreme_reduction import quasi_extreme_reduction
from MILP_with_gurobi_indicators import MILP_with_gurobi_indicators
from local_search import local_search_alg_2
from genetic import genetic_algorithm_alg4
from memetic import memetic_algorithm_alg_5
import numpy

import sys
from os.path import join

STDOUTPUT = sys.stdout
LOGDIR = "logs"


def generations_to_csv(generations, logdir=LOGDIR, logfile_prefix="generations_log", alg="", sig=""):
    filename = join(logdir, f"{logfile_prefix}_{alg}_{sig}.csv")
    with open(filename, "w") as f:
        f.write("number,best_value,not_impr,#_indiv,#_balanced,#_unbalanced,best_b,best_u,worst_b,worst_u,#_distinct_indiv,lps,time,total_time\n")
        for igen, gen_data in enumerate(generations.values()):
            f.write(f"{igen+1},{gen_data['best_value']},{gen_data['not_impr']},{gen_data['#_indiv']},{gen_data['#_balanced']},{gen_data['#_unbalanced']},{gen_data['best_b']},{gen_data['best_u']},{gen_data['worst_b']},{gen_data['worst_u']},{gen_data['#_distinct_indiv']},{gen_data['lps']},{gen_data['time']},{gen_data['total_time']}\n")



def process_instance(sl, su, dl, du, C, sig="", external_log=False, logdir=LOGDIR, logfile="experiments_memetic_computing", seeds=None, number_of_MILPs=1, alg2=True, alg3=True, alg4=True, alg5=True, exp='none'):

    outfile = None
    if external_log:
        outfile = open(join(logdir, f"{logfile}_{sig}.txt"), "a")
        sys.stdout = outfile

    print("----- MILP with Gurobi indicators -----")
    for milp_run in range(number_of_MILPs):
        MILP_with_gurobi_indicators(sl, su, dl, du, C, sig, time_limit=60)

    if seeds is None:
        seeds = [numpy.random.randint(2**32)]

    objvals = {}
    times = {}
    lp_counts = {}
    improved_solutions = {}

    for seed in seeds:

        #quasi_extreme_reduction(sl, su, dl, du, C, sig)

        print(f"Using random seed: {seed}")
        if alg2:
            print("----- Local Search Algorithm 2 (first improving) -----")
            r = local_search_alg_2(sl, su, dl, du, C, sig, tries=1, numpy_random_seed=seed)
            objvals.setdefault("Alg2_first_improving", []).append(r[0])
            times.setdefault("Alg2_first_improving", []).append(r[5])
            lp_counts.setdefault("Alg2_first_improving", []).append(r[4])
            improved_solutions.setdefault("Alg2_first_improving", []).append(r[3])
        if alg3:
            print("----- Local Search Algorithm 3 (all neighbors) -----")
            r = local_search_alg_2(sl, su, dl, du, C, sig, tries=1, numpy_random_seed=seed, all_neighbors=True)
            objvals.setdefault("Alg3_all_neighbors", []).append(r[0])
            times.setdefault("Alg3_all_neighbors", []).append(r[5])
            lp_counts.setdefault("Alg3_all_neighbors", []).append(r[4])
            improved_solutions.setdefault("Alg3_all_neighbors", []).append(r[3])
        if alg4:
            #genetic_algorithm_alg4(sl, su, dl, du, C, sig, numpy_random_seed=seed)
            print("----- Genetic Algorithm Algorithm 4 -----")
            r = genetic_algorithm_alg4(sl, su, dl, du, C, sig,
                                shifting_strategy='shift_to_constant_best/worst',
                                mutate_identical_individuals_threshold=2,
                                mutate_identical_individuals_strategy="fixed_threshold",
                                population_size=30,
                                max_generations_without_improvement=20,
                                numpy_random_seed=seed,
                                tournament_random_seed=seed,
                                best_to_worst_ratio_for_shift=3,
                                crossover_probability=1,
                                selection_strategy='tournament',
                                tournament_size=3
                                )
            objvals.setdefault("Genetic_Alg4", []).append(r[0])
            times.setdefault("Genetic_Alg4", []).append(r[4])
            lp_counts.setdefault("Genetic_Alg4", []).append(r[5])
            improved_solutions.setdefault("Genetic_Alg4", []).append(r[6])
        print("----- Memetic Algorithm Algorithm 5 -----")
        if alg5:
            r = memetic_algorithm_alg_5(sl, su, dl, du, C, sig,
                                    shifting_strategy='shift_to_constant_best/worst',
                                    mutate_identical_individuals_threshold=2,
                                    mutate_identical_individuals_strategy="fixed_threshold",
                                    population_size=30,
                                    max_generations_without_improvement=20,
                                    numpy_random_seed=seed,
                                    tournament_random_seed=seed,
                                    best_to_worst_ratio_for_shift=3,
                                    crossover_probability=1,
                                    selection_strategy='tournament',
                                    tournament_size=3,
                                    local_search_probability=0.7,
                                    all_neighbors_probability=0.5,
                                    mutation_probability_balanced=0.1,
                                    mutation_probability_unbalanced=0.7
                                    )
            objvals.setdefault("Memetic_Alg5", []).append(r[0])
            times.setdefault("Memetic_Alg5", []).append(r[4])
            lp_counts.setdefault("Memetic_Alg5", []).append(r[5])
            improved_solutions.setdefault("Memetic_Alg5", []).append(r[6])
    print("===== Summary =====")
    stored = {}
    for method in objvals.keys():
        avg_objval = sum(objvals[method]) / len(objvals[method])
        min_objval = min(objvals[method])
        max_objval = max(objvals[method])
        avg_time = sum(times[method]) / len(times[method])
        min_time = min(times[method])
        max_time = max(times[method])
        avg_lpcount = sum(lp_counts[method]) / len(lp_counts[method])
        avg_number_solutions = sum(improved_solutions[method]) / len(improved_solutions[method])
        stored[method] = {
            'avg_objval': avg_objval,
            'min_objval': min_objval,
            'max_objval': max_objval,
            'avg_time': avg_time,
            'min_time': min_time,
            'max_time': max_time,
            'avg_lpcount': avg_lpcount,
            'avg_number_solutions': avg_number_solutions
        }
        print(f"Method: {method}, Average Objective Value: {avg_objval}, Average Time: {avg_time}, Min Objective Value: {min_objval}, Max Objective Value: {max_objval}, Min Time: {min_time}, Max Time: {max_time}, Runs: {len(objvals[method])}, Average LPs: {avg_lpcount}, Average Improved Solutions: {avg_number_solutions}")

    if exp == "exp2":
        f = open(join(logdir, f"exp2_summary_{logfile}.txt"), "a")
        f.write(f"{sig},{stored['Alg2_first_improving']['max_objval']},{stored['Alg2_first_improving']['avg_lpcount']}, {stored['Alg2_first_improving']['avg_number_solutions']},{stored['Alg3_all_neighbors']['max_objval']},{stored['Alg3_all_neighbors']['avg_lpcount']},{stored['Alg3_all_neighbors']['avg_number_solutions']}\n")
        f.close()

    if exp == "exp3":
        seed = seeds[0]
        f = open(join(logdir, f"exp3_genetics_log_{sig}.txt"), "a")
        f.write(f'alg,population_size,selection_strategy,max_generations_without_improvement,objective_value,generation_number,time,lp_count,improved_solutions,total_time\n')
        f.close()

        for population_size in [10,30,50,100]:
            for selection_strategy in ['tournament', 'linear_shift']:
                for max_generations_without_improvement in [5,20]:
                    print("----- Genetic Algorithm Algorithm 4 -----")
                    r = genetic_algorithm_alg4(sl, su, dl, du, C, sig,
                                        shifting_strategy='shift_to_constant_best/worst',
                                        mutate_identical_individuals_threshold=2,
                                        mutate_identical_individuals_strategy="fixed_threshold",
                                        population_size=population_size,
                                        max_generations_without_improvement=max_generations_without_improvement,
                                        numpy_random_seed=seed,
                                        tournament_random_seed=seed,
                                        best_to_worst_ratio_for_shift=3,
                                        crossover_probability=1,
                                        selection_strategy=selection_strategy,
                                        tournament_size=3
                                        )

                    # r = best_value, best_a, best_sd, generation_number, best_found_time, total_lps, total_improvements, stats['generations']
                    generations_to_csv(r[7], logdir=logdir, logfile_prefix="exp3_generations_log", alg="Genetic_Alg4", sig=sig+f"_pop{population_size}_sel{selection_strategy}_mgwi{max_generations_without_improvement}")

                    f = open(join(logdir, f"exp3_genetics_log_{sig}.txt"), "a")
                    f.write(f'Genetic_Alg4,{population_size},{selection_strategy},{max_generations_without_improvement},{r[0]},{r[3]},{r[4]},{r[5]},{r[6]},{r[7][r[3]-1]["total_time"]}\n')
                    f.close()

                    objvals.setdefault("Genetic_Alg4", []).append(r[0])
                    times.setdefault("Genetic_Alg4", []).append(r[4])
                    lp_counts.setdefault("Genetic_Alg4", []).append(r[5])
                    improved_solutions.setdefault("Genetic_Alg4", []).append(r[6])

                    print("----- Memetic Algorithm Algorithm 5 -----")
                    r = memetic_algorithm_alg_5(sl, su, dl, du, C, sig,
                                            shifting_strategy='shift_to_constant_best/worst',
                                            mutate_identical_individuals_threshold=2,
                                            mutate_identical_individuals_strategy="fixed_threshold",
                                            population_size=population_size,
                                            max_generations_without_improvement=max_generations_without_improvement,
                                            numpy_random_seed=seed,
                                            tournament_random_seed=seed,
                                            best_to_worst_ratio_for_shift=3,
                                            crossover_probability=1,
                                            selection_strategy=selection_strategy,
                                            tournament_size=3,
                                            local_search_probability=0.7,
                                            all_neighbors_probability=0.5,
                                            mutation_probability_balanced=0.1,
                                            mutation_probability_unbalanced=0.7
                                            )
                    generations_to_csv(r[7], logdir=logdir, logfile_prefix="exp3_generations_log", alg="Memetic_Alg5", sig=sig+f"_pop{population_size}_sel{selection_strategy}_mgwi{max_generations_without_improvement}")

                    f = open(join(logdir, f"exp3_genetics_log_{sig}.txt"), "a")
                    f.write(f'Memetic_Alg5,{population_size},{selection_strategy},{max_generations_without_improvement},{r[0]},{r[3]},{r[4]},{r[5]},{r[6]},{r[7][r[3]-1]["total_time"]}\n')
                    f.close()







    if external_log:
        sys.stdout = STDOUTPUT
        outfile.close()


sizes = [
    [20,20],
    ]

instance_range = range(10)
log_prefix = "xie"

exp='none'

numpy.random.seed(42)

# ######################################
# # Exp 1: Varying random seeds, 5 times
# number_seeds = 5
# seeds = []
# for _ in range(number_seeds):
#     seeds.append(numpy.random.randint(2**32))

# alg2 = True
# alg3 = True
# alg4 = True
# alg5 = True

# number_of_MILPs = 5
# # End Exp 1
# ######################################

# #######################################
# # Exp 2: local search only, 10 times
# seeds = []
# number_of_MILPs = 0
# number_seeds = 10
# for _ in range(number_seeds):
#     seeds.append(numpy.random.randint(2**32))
# alg2 = True
# alg3 = True
# alg4 = False
# alg5 = False

# exp="exp2"
# # End Exp 2
# #######################################

#######################################
# Exp 3: genetic and memetic only, 5 times, ad hoc running (all algs False)
seeds = []
number_of_MILPs = 0
number_seeds = 5
for _ in range(number_seeds):
    seeds.append(numpy.random.randint(2**32))
alg2 = False
alg3 = False
alg4 = False
alg5 = False

exp="exp3"
instance_range = [9]
# End Exp 3
#######################################


for i in instance_range:
    for size in sizes:
        instance = instances.load_xie_instance(size, i)
        process_instance(**instance, sig=f"{log_prefix}_{size[0]}x{size[1]}_{i}",external_log=True, seeds=seeds, number_of_MILPs=number_of_MILPs, alg2=alg2, alg3=alg3, alg4=alg4, alg5=alg5, exp=exp)

