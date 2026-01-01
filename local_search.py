import time
import numpy as np
import gurobipy as G
from copy import deepcopy

from itp_util import optimize_TP, make_feasible, compute_scenario

G.setParam("OutputFlag", 0)
G.setParam("LogToConsole", 0)


def local_search_alg_2(sl, su, dl, du, C, sig="", tries=1, log_to_console=False, external_log=False, initial="random", initial_scenario=None, print_output=True, all_neighbors=False, numpy_random_seed=None):
    """
    Local search acts on the space of quasi-extreme scenarios. Two variants of the algorithm are implemented:
    - first improving neighbor (all_neighbors = False)
    - best improving neighbor (all_neighbors = True)
    Args:
        sl: lower bounds on supply (list)
        su: upper bounds on supply (list)
        dl: lower bounds on demand (list)
        du: upper bounds on demand (list)
        C: cost matrix (list of lists)
        sig: if not empty, the Gurobi log file will be set to 'gurobi_log/local_search_alg_1-{m}-{n}-{sig}'
    `initial` can take values
        - "random": generate a random quasi-extreme scenario
        - "given":  use the scenario provided in `initial_scenario` argument
    `all_neighbors`:    if False, local search moves to the first improving neighbor,
                        otherwise it tries all the neighbors and moves to the best neighbor
    """
    G.setParam("LogToConsole", log_to_console)
    G.setParam("OutputFlag", 0)

    start = time.time()
    if numpy_random_seed:
        np.random.seed(numpy_random_seed)
    m = len(sl)
    n = len(dl)
    sl = np.array(sl)
    su = np.array(su)
    dl = np.array(dl)
    du = np.array(du)
    C = np.array(C)
    sdiam = su - sl
    ddiam = du - dl
    adiam = np.concatenate((sdiam, ddiam))

    if sig and external_log:
        G.setParam('LogFile', f'gurobi_log/local_search_alg_1-{m}-{n}-{sig}')
        G.setParam('OutputFlag', 1)

    # strong infeasbility test
    if sum(su) < sum(dl):
        print("No feasible solution exists")
        return "No feasible solution exists"

    # strong feasibility test
    if sum(sl) > sum(du):
        status, objval, x = optimize_TP(C, sl, du)
        print(f"Optimal value: {objval}, strongly feasible")
        return f"Optimal value: {objval}, strongly feasible"

    best_value = -np.inf
    lp_count = 0
    best_a = None
    best_aact = None
    best_solution_count = 0

    for _ in range(tries):
        best_local_value = -np.inf
        solution_count = 0
        best_local_a = None
        best_local_aact = None
        #####################
        # initial solution
        a = np.zeros(m + n)
        al = [sl.copy(), dl.copy()]
        au = [su.copy(), du.copy()]

        if initial == "random":
            """Generate a random quasi-extreme scenario.
            The generated scenario is guaranteed to be feasible.
            """
            a[:m] = -1
            a[m:] = 1
            s = np.array(sl)
            d = np.array(du)

            # randomly permute number 0 to m + n - 1
            perm = np.random.permutation(m + n)
            i = 0
            index = -1
            while sum(s) < sum(d):
                index = perm[i]
                if index < m:
                    s[index] = su[index]
                    a[index] = 1
                else:
                    d[index - m] = dl[index - m]
                    a[index] = -1
                i += 1

            free_var = index
            free_type = -1 if index < m else 1
            free_coord = (free_type + 1) // 2
            free_rel_index = index if index < m else index - m
            a[index] = 0
            if index < m:
                s[index] = s[index] - (sum(s) - sum(d))
            else:
                d[index - m] = d[index - m] - (sum(d) - sum(s))
            aact = [s, d]
        elif initial == "given":
            """Use the provided scenario as initial solution.
            The provided scenario is expected to be feasible and quasi-extreme.
            """
            assert initial_scenario is not None
            a = initial_scenario.copy()

            s, d = compute_scenario(a, (sl, su, dl, du))
            if sum(s) < sum(d):
                a,s,d = make_feasible(a, C, (sl, su, dl, du))

            aact = [s, d]

            i = 0
            for i in range(len(a)):
                if a[i] == 0:
                    break
            free_var = i
            free_type = -1 if free_var < m else 1
            free_coord = (free_type + 1) // 2
            free_rel_index = free_var if free_var < m else free_var - m
        else:
            raise ValueError("Unknown initial scenario type")

        ########################
        # Prepare LP model
        model = G.Model()
        x = model.addVars(m, n, vtype=G.GRB.CONTINUOUS, lb=0, obj=C)
        model.update()
        supply_constraints = []
        for i in range(m):
            supply_constraints.append(
                model.addConstr(sum(x[i, j] for j in range(n)) <= s[i]))
        demand_constraints = []
        for j in range(n):
            demand_constraints.append(
                model.addConstr(sum(x[i, j] for i in range(m)) == d[j]))
        model.update()
        aconstraints = [supply_constraints, demand_constraints]

        model.optimize()
        lp_count += 1
        assert model.status == G.GRB.OPTIMAL
        if best_local_value < model.objVal:
            best_local_value = model.objVal
            best_local_a = a.copy()
            best_local_aact = deepcopy(aact)
        solution_count = 1

        ########################
        # local search algorithm

        perm = np.random.permutation(m + n)

        while True:
            improved = False
            best_scenario = deepcopy(aact)
            for j in range(m + n):
                # print([con.RHS for con in supply_constraints], [con.RHS for con in demand_constraints])
                i = perm[j]
                if i == free_var:
                    continue

                i_type = -1 if i < m else 1    # -1 for supply, 1 for demand
                i_coord = (i_type + 1) // 2    # 0 for supply, 1 for demand
                i_rel_index = i if i < m else i - m   # relative index of i in its type
                i_change = -a[i] * adiam[i]    # if a[i] == 1, we are going from the upper bound to the lower bound and vice versa

                if free_type * i_type * a[i] == 1:
                    free_change = au[free_coord][free_rel_index] - aact[free_coord][free_rel_index]
                else:
                    free_change = al[free_coord][free_rel_index] - aact[free_coord][free_rel_index]

                free_old_RHS = aconstraints[free_coord][free_rel_index].RHS
                i_old_RHS = aconstraints[i_coord][i_rel_index].RHS

                # print(free_change, i_change)
                min_change = min(abs(free_change), abs(i_change))
                i_change = np.sign(i_change) * min_change
                free_change = np.sign(free_change) * min_change

                aconstraints[free_coord][free_rel_index].RHS = free_old_RHS + free_change
                aconstraints[i_coord][i_rel_index].RHS = i_old_RHS + i_change

                model.optimize()
                lp_count += 1
                # print(model.status, aact, free_var, free_change, i, i_change, al, au)
                # print([con.RHS for con in supply_constraints], [con.RHS for con in demand_constraints])
                assert model.status == G.GRB.OPTIMAL
                #print(model.objval)

                if model.objVal > best_local_value:
                    improved = True
                    best_local_value = model.objVal
                    best_scenario[free_coord][free_rel_index] = aact[free_coord][free_rel_index] + free_change
                    best_scenario[i_coord][i_rel_index] = aact[i_coord][i_rel_index] + i_change
                    best_i = i
                    if not all_neighbors:
                        break

                aconstraints[free_coord][free_rel_index].RHS = free_old_RHS
                aconstraints[i_coord][i_rel_index].RHS = i_old_RHS
                model.update()

            if improved:
                solution_count += 1
                aact = best_scenario
                i = best_i
                i_type = -1 if i < m else 1    # -1 for supply, 1 for demand
                i_coord = (i_type + 1) // 2    # 0 for supply, 1 for demand
                i_rel_index = i if i < m else i - m   # relative index of i in its type
                i_change = -a[i] * adiam[i]    # if a[i] == 1, we are
                if aact[i_coord][i_rel_index] > al[i_coord][i_rel_index] and aact[i_coord][i_rel_index] < au[i_coord][i_rel_index]:
                    a[free_var] = free_type * i_type * a[i]
                    free_var = i
                    free_type = -1 if free_var < m else 1
                    free_coord = (free_type + 1) // 2
                    free_rel_index = free_var if free_var < m else free_var - m
                    a[free_var] = 0
                else:
                    a[i] *= -1
                best_local_a = a.copy()
                best_local_aact = deepcopy(aact)


            else:
                break
        if best_local_value > best_value:
            best_value = best_local_value
            best_a = best_local_a
            best_aact = best_local_aact
            best_solution_count = solution_count

    end = time.time()
    if print_output:
        print(best_value, best_a, best_aact, best_solution_count, lp_count, end - start)
    return (best_value, best_a, best_aact, best_solution_count, lp_count, end - start)

