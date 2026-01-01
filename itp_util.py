import numpy as np
import gurobipy as G

GUROBI_OUTPUT = 0

G.setParam("OutputFlag", GUROBI_OUTPUT)

def make_feasible(a, C, data):
    s, d = compute_scenario(a, data)
    sl, su, dl, du = data
    m = len(sl)
    n = len(dl)

    perm = np.random.permutation(m+n)
    i = 0

    while sum(s) < sum(d):
        index = perm[i]
        if index < m:
            if a[index] < 1:
                if a[index] == -1:
                    a[index] = 1
                else:
                    pass
                s[index] = su[index]
        else:
            if a[index] > -1:
                if a[index] == 1:
                    a[index] = -1
                else:
                    pass
                d[index - m] = dl[index - m]
        i += 1

    return a, s, d


def compute_scenario(a, data):
    sl, su, dl, du = data
    m = len(sl)
    n = len(dl)
    s = np.array(sl)
    d = np.array(dl)
    free_index = -1
    for i in range(m+n):
        if a[i] == 0:
            free_index = i
        if a[i] == 1:
            if i < m:
                s[i] = su[i]
            else:
                d[i - m] = du[i - m]
    assert free_index >= 0
    if free_index < m:
        s[free_index] = max(sl[free_index], min(su[free_index], sum(d) - sum(s) + sl[free_index]))
    else:
        d[free_index - m] = min(du[free_index-m], max(dl[free_index-m], sum(s) - sum(d) + dl[free_index-m]))
    return s, d


def generate_random_scenario(sl, su, dl, du, unbalanced=False, unbalanced_probability=0.5):
    m = len(sl)
    n = len(dl)
    data = (sl, su, dl, du)

    a = np.zeros(m + n)

    a[:m] = -1
    a[m:] = 1
    s = list(sl)
    d = list(du)

    # randomly permute number 0 to m + n - 1
    perm = np.random.permutation(m + n)
    i = 0
    index = perm[i]

    while sum(s) < sum(d):
        index = perm[i]
        if index < m:
            s[index] = su[index]
            a[index] = 1
        else:
            d[index - m] = dl[index - m]
            a[index] = -1
        i += 1

    if unbalanced:
        while i < m + n:
            index = perm[i]
            if index < m:
                s[index] = su[index]
                a[index] = 1
            else:
                d[index - m] = dl[index - m]
                a[index] = -1
            i += 1
            if np.random.random() < unbalanced_probability:
                break
        a[index] = 0
        if index < m:
            s[index] = max(sl[index], s[index] - (sum(s) - sum(d)))
        else:
            d[index - m] = min(du[index - m], d[index - m] - (sum(d) - sum(s)))
    else:
        a[index] = 0
        if index < m:
            s[index] = s[index] - (sum(s) - sum(d))
        else:
            d[index - m] = d[index - m] - (sum(d) - sum(s))

    # verification
    s, d = compute_scenario(a, data)
    if unbalanced:
        assert sum(s) >= sum(d)
    else:
        assert sum(s) == sum(d)

    return a


def optimize_TP(C, s, d):
    """Solve the transportation problem using Gurobi.
    Args:
        C: cost matrix (list of lists)
        s: supply vector (list)
        d: demand vector (list)
        Returns:
            status: Gurobi status code
            objVal: optimal objective value
            x: optimal transportation plan (list of lists)
        """
    m = len(s)
    n = len(d)

    if sum(s) < sum(d):
        return G.GRB.INFEASIBLE, None, None
    else:
        model = G.Model()
        x = model.addVars(m, n, vtype=G.GRB.CONTINUOUS, lb=0, obj=C)
        model.update()

        model.addConstrs((sum(x[i, j] for j in range(n)) <= s[i] for i in range(m)))
        model.addConstrs((sum(x[i, j] for i in range(m)) == d[j] for j in range(n)))
        model.optimize()

        return model.status, model.objVal, [[x[i, j].X for j in range(n)] for i in range(m)]
