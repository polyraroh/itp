import gurobipy as G
from copy import copy

GUROBI_CONSOLE_OUTPUT = 0



def mez(skutecna, horni, dolni):
    if skutecna == horni:
        return 1
    elif skutecna == dolni:
        return 1.01
    else:
        return 0


def MILP_with_gurobi_indicators(sl, su, dl, du, C, sig='', time_limit=1500):
    """
    Uses Gurobi's indicator constraints.
    """

    G.setParam("LogToConsole", GUROBI_CONSOLE_OUTPUT)
    G.setParam("OutputFlag", GUROBI_CONSOLE_OUTPUT)

    m = len(sl)
    n = len(dl)



    if sig:
        G.setParam('LogFile', f'gurobi_log/gurobi_log-{m}-{n}-{sig}')
        G.setParam('OutputFlag', 1)

    model = G.Model()
    # model.setParam('MIPFocus', 3)
    model.setParam('TimeLimit', time_limit)
    #model.setParam('Heuristics', 0.1)
    model.setParam('Presolve', 2)
    #model.setParam('MIPFocus', 1)
    model.setAttr("ModelSense", 1)
    # model.setParam("NonConvex", 2)

    x = model.addVars(m, n, vtype=G.GRB.CONTINUOUS, lb=0, obj=C)
    u = model.addVars(m, ub=0, lb=-G.GRB.INFINITY)
    v = model.addVars(n, lb=-G.GRB.INFINITY)

    model.update()

    # find an initial optimal solution
    initial_constraints = []
    ss = sum(su)
    sd = sum(du)
    flow = min(ss, sd)
    sinitial = copy(sl)
    dinitial = copy(dl)
    acs = sum(sinitial)
    acd = sum(dinitial)

    if acs <= flow:
        for i in range(m):
            sinitial[i] += min(flow - acs, su[i] - sl[i])
            acs += sinitial[i] - sl[i]
            if flow <= acs:
                break

    if acd <= flow:
        for j in range(n):
            dinitial[j] += min(flow - acd, du[j] - dl[j])
            acd += dinitial[j] - dl[j]
            if flow <= acd:
                break

    for i in range(m):
        initial_constraints.append(
            model.addConstr(sum(x[i, j] for j in range(n)) <= sinitial[i]))

    for j in range(n):
        initial_constraints.append(
            model.addConstr(sum(x[i, j] for i in range(m)) == dinitial[j]))

    model.optimize()

    for i in range(m):
        u[i].start = initial_constraints[i].getAttr("Pi")

    for j in range(n):
        v[j].start = initial_constraints[m + j].getAttr("Pi")

    for i in range(m):
        for j in range(n):
            x[i, j].start = x[i, j].X

    ind = model.addVars(m, n, vtype=G.GRB.BINARY)
    ind2 = model.addVars(m, vtype=G.GRB.BINARY)

    for i in range(m):
        if u[i].start == 0:
            ind2[i].start == 1

    for i in range(m):
        for j in range(n):
            if u[i].start + v[j].start == x[i, j].obj:
                ind[i, j] == 1

    for constr in initial_constraints:
        model.remove(constr)

    model.setAttr("ModelSense", -1)

    model.update()

    for i in range(m):
        model.addConstr(sum(x[i, j] for j in range(n)) <= su[i], name=f'supply{i}')

    for j in range(n):
        model.addRange(sum(x[i, j] for i in range(m)), dl[j], du[j], name=f'demand{j}')

    for i in range(m):
        model.addGenConstrIndicator(ind2[i], True, u[i] == 0, name=f'ind2{i}')
        model.addConstr(-sum(x[i, j]
                             for j in range(n)) + sl[i] <= ind2[i] * sl[i], name=f'complementarity_dual{i}')
        for j in range(n):
            pass
            model.addConstr(u[i] + v[j] <= C[i][j], name=f'dual{i},{j}')
            model.addConstr(x[i, j] <= ind[i, j] * min(su[i], du[j]), name=f'complementarity_primal{i},{j}')
            model.addGenConstrIndicator(ind[i, j], True,
                                        u[i] + v[j] == C[i][j], name=f'ind{i},{j}')
            # model.addConstr((C[i][j] - u[i] - v[j]) * x[i, j] == 0)

    # very slow
    # model.addConstr(
        # sum(ind[i, j] for i in range(m) for j in range(n)) == m + n-1)

    # model._stored_minute = False
    # model._terminated = False
    # model._one_minute_bound = 0
    # model._one_minute_obj = 0
    # model._time = 0

    model.optimize()
    # if model.status == 2:
    # print(model.objVal)
    # for i in range(m):
    # for j in range(n):
    # print(x[i, j].X)

    #print(f"{m};{n};{model.ObjVal};{model.ObjBound};{model.Runtime};0")
    #print(sum(x[i, j].X for i in range(m) for j in range(n)), sum(du[j] for j in range(n)))
    s = [0] * m
    d = [0] * n
    for i in range(m):
        if u[i].X == 0:
            s[i] = su[i]
        else:
            s[i] = sum(x[i, j].X for j in range(n))
    for j in range(n):
        d[j] = sum(x[i, j].X for i in range(m))

    #print(m, sum(mez(s[i], su[i], sl[i]) for i in range(m)))
    #print(n, sum(mez(d[j], du[j], dl[j]) for j in range(n)))
    #print([(sl[i], s[i]) for i in range(m)], [(dl[j], d[j]) for j in range(n)])

    # verifikace
    ver = G.Model()
    x = ver.addVars(m, n, lb=0, obj=C, vtype=G.GRB.CONTINUOUS)
    ver.update()
    for i in range(m):
        ver.addConstr(sum(x[i, j] for j in range(n)) <= s[i], name=f'supply{i}')

    for j in range(n):
        ver.addConstr(sum(x[i, j] for i in range(m)) == d[j], name=f'demand{j}')

    ver.optimize()
    if ver.status != G.GRB.OPTIMAL:
        raise ValueError("Verification model not optimal")

    #print(ver.objval, sum(d), sum(s))
    print(f"{m};{n};{model.ObjVal};{model.ObjBound};{model.Runtime};0;{ver.objVal}")
