import gurobipy as G

GUROBI_OUTPUT = 0

G.setParam("OutputFlag", GUROBI_OUTPUT)


def quasi_extreme_reduction(sl, su, dl, du, C, name="", log_scenario_list=False, logdir="logs", logfile="last_quasi_extreme_scenario_list.txt"):
    """
    LION -- Algorithm 1.
    """
    # store number of variables
    m = len(sl)
    n = len(dl)

    if log_scenario_list:
        f = open(f"{logdir}/{logfile}", "w")
        f.write(f"Scenario list for {name}\n")

    # globals for storing the best solution
    best = 0
    beststring = ""

    # preparing the main LP model.
    model = G.Model()
    x = model.addVars(m, n, vtype=G.GRB.CONTINUOUS, lb=0, obj=C)
    model.update()
    supply_constraints = []
    for i in range(m):
        supply_constraints.append(
            model.addConstr(sum(x[i, j] for j in range(n)) <= sl[i]))
    demand_constraints = []
    for j in range(n):
        demand_constraints.append(
            model.addConstr(sum(x[i, j] for i in range(m)) == dl[j]))
    model.update()

    y = [-1] * n
    z = [0] * n
    a = [1] * n

    while True:
        demands = sum(constraint.RHS for constraint in demand_constraints)

        for i in range(m):
            mm = m - 1
            aux_supply_constraints = supply_constraints[:i] + supply_constraints[i + 1:]
            aux_sl = sl[:i] + sl[i + 1:]
            aux_su = su[:i] + su[i + 1:]
            w = [-1] * mm
            zz = [0] * mm
            aa = [1] * mm
            while True:
                suffix = ""
                aux_supplies = sum(constraint.RHS for constraint in aux_supply_constraints)
                if demands - aux_supplies < sl[i]:
                    suffix = 'demands too low'

                if demands - aux_supplies > su[i]:
                    suffix = 'demands too high'

                supply_constraints[i].RHS = min(max(demands - aux_supplies, sl[i]), su[i])

                if suffix != 'demands too high':
                    model.optimize()
                if suffix == 'demands too high' or not hasattr(model, "objval"):
                    if log_scenario_list:
                        f.write(f'infeasible {(sum(w)+(m-1))/2} {(sum(y)+n)/2} free supply {i} {w} {w} {[constraint.RHS for constraint in supply_constraints]} {y} {[constraint.RHS for constraint in demand_constraints]} {suffix} {demands}\n')
                    # print(i,w,y,"infeasible", suffix)
                    pass
                else:
                    if log_scenario_list:
                        f.write(f'{model.objVal} {(sum(w)+(m-1))/2} {(sum(y)+n)/2} free supply {i} {w} {[constraint.RHS for constraint in supply_constraints]} {y} {[constraint.RHS for constraint in demand_constraints]} {suffix} {demands}\n')
                    if model.objval > best:
                        best = model.objval
                        beststring = f'{model.objVal} {(sum(w)+(m-1))/2} {(sum(y)+n)/2} free supply {i} {w} {[constraint.RHS for constraint in supply_constraints]} {y} {[constraint.RHS for constraint in demand_constraints]} {suffix} {demands}'
                    # print(model.objVal, (sum(w)+(m-1))/2, (sum(y)+n)/2,  i, w, y, suffix)

                if zz == aa:
                    aux_supply_constraints[-1].RHS = aux_sl[-1]
                    break

                k = zz.index(0)
                for ii in range(k):
                    zz[ii] = 0
                zz[k] = 1

                w[k] = - w[k]
                if w[k] == 1:
                    aux_supply_constraints[k].RHS = aux_su[k]
                else:
                    aux_supply_constraints[k].RHS = aux_sl[k]
                model.update()

            supply_constraints[i].RHS = sl[i]
            model.update()

        if z == a:
            break

        k = z.index(0)
        for i in range(k):
            z[i] = 0
        z[k] = 1

        y[k] = -y[k]
        if y[k] == 1:
            demand_constraints[k].RHS = du[k]
        else:
            demand_constraints[k].RHS = dl[k]
        model.update()

    for i in range(m):
        supply_constraints[i].RHS = sl[i]
    for j in range(n):
        demand_constraints[j].RHS = dl[j]

    y = [-1] * m
    z = [0] * m
    a = [1] * m

    while True:

        supplies = sum(constraint.RHS for constraint in supply_constraints)

        for j in range(n):
            nn = n - 1
            aux_demand_constraints = demand_constraints[:j] + demand_constraints[j + 1:]
            aux_dl = dl[:j] + dl[j + 1:]
            aux_du = du[:j] + du[j + 1:]
            w = [-1] * nn
            zz = [0] * nn
            aa = [1] * nn
            while True:
                suffix = ""
                aux_demands = sum(constraint.RHS for constraint in aux_demand_constraints)
                if supplies - aux_demands < dl[j]:
                    suffix = 'supplies too low'

                if supplies - aux_demands > du[j]:
                    suffix = 'supplies too high'

                demand_constraints[j].RHS = min(max(supplies - aux_demands, dl[j]), du[j])

                if suffix != 'supplies too low':
                    model.optimize()
                if suffix == 'supplies too low' or not hasattr(model, "objval"):
                    if log_scenario_list:
                        f.write(f'infeasible {(sum(w)+(n-1))/2} {(sum(y)+m)/2} free demand {j} {w} {[constraint.RHS for constraint in supply_constraints]} {y} {[constraint.RHS for constraint in demand_constraints]} {suffix} {supplies}\n')
                    # print(i,w,y,"infeasible", suffix)
                    pass
                else:
                    if log_scenario_list:
                        f.write(f'{model.objVal} {(sum(w)+(n-1))/2} {(sum(y)+m)/2} free demand {j} {w} {[constraint.RHS for constraint in supply_constraints]} {y} {[constraint.RHS for constraint in demand_constraints]} {suffix} {supplies}\n')
                    if model.objval > best:
                        best = model.objval
                        beststring = f'{model.objVal} {(sum(w)+(n-1))/2} {(sum(y)+m)/2} free demand {j} {w} {[constraint.RHS for constraint in supply_constraints]} {y} {[constraint.RHS for constraint in demand_constraints]} {suffix} {supplies}'
                    # print(model.objVal, (sum(w)+(m-1))/2, (sum(y)+n)/2,  i, w, y, suffix)

                if zz == aa:
                    aux_demand_constraints[-1].RHS = aux_dl[-1]
                    break

                k = zz.index(0)
                for ii in range(k):
                    zz[ii] = 0
                zz[k] = 1

                w[k] = - w[k]
                if w[k] == 1:
                    aux_demand_constraints[k].RHS = aux_du[k]
                else:
                    aux_demand_constraints[k].RHS = aux_dl[k]
                model.update()

            demand_constraints[j].RHS = dl[j]
            model.update()

        if z == a:
            break

        k = z.index(0)
        for i in range(k):
            z[i] = 0
        z[k] = 1

        y[k] = -y[k]
        if y[k] == 1:
            supply_constraints[k].RHS = su[k]
        else:
            supply_constraints[k].RHS = sl[k]
        model.update()
    if log_scenario_list:
        f.close()
    print("Quasi-extreme:", beststring)
    return beststring
