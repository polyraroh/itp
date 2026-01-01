import gurobipy as G
import time as t
import numpy as np
from os import path
from subprocess import Popen, DEVNULL

G.setParam('OutputFlag', 0)

header = r"""
\documentclass[tikz]{standalone}
\tikzset{
    sources/.style = {
            draw=black,
            fill=green,
            circle,
            minimum size = 0.7cm
    },
    destinations/.style = {
            draw=black,
            fill=blue,
            circle,
            minimum size = 0.7cm
    },
    arrow/.style = {
        ->,
        gray!50,
    },
    empharrow/.style = {
    ->,
    line width=1.2,
    brown
    }
}
\begin{document}
\begin{tikzpicture}[yscale=-1]
"""

footer = r"""
\end{tikzpicture}
\end{document}
"""

VIS_DIR = "./vis_dir"

def visualize(obj, x, s, d, fname):
    lines = []
    lines.append(header)
    internodespace = 1.8

    m, n = x.shape
    print(m, n)
    for i in range(m):
        lines.append(r'\node [sources] (s{}) at (0,{}) {{$S_{}$}};'.format(
            i, internodespace * (i - (m + 1) / 2), i + 1))
        lines.append(r'\node[anchor=east] at (s{}.west) {{{}}};'.format(
            i, s[i]))
    for j in range(n):
        lines.append(
            r'\node [destinations] (d{}) at (2.5,{}) {{$D_{}$}};'.format(
                j, internodespace * (j - (n + 1) / 2), j + 1))
        lines.append(r'\node[anchor=west] at (d{}.east) {{{}}};'.format(
            j, d[j]))

    # for i in range(m):
    # for j in range(n):
    # if x[i, j] > 0:
    # lines.append(
    # r'\draw[->,line width=0.5pt] (s{}) -- (d{}) node[fill=white,sloped,pos=0.3,inner sep=1mm] {{\phantom{{{}}}}};'
    # .format(i, j, int(x[i, j])))

    for i in range(m):
        for j in range(n):
            if x[i, j] == 0:
                lines.append(r'\draw[arrow] (s{}) -- (d{});'.format(i, j))

    for i in range(m):
        for j in range(n):
            if x[i, j] > 0:
                lines.append(r'\draw[empharrow] (s{}) -- (d{}) ;'.format(
                    i,
                    j,
                ))

    for i in range(m):
        for j in range(n):
            if x[i, j] > 0:
                lines.append(
                    r'\path[empharrow] (s{}) -- (d{}) node[fill=white,pos=0.8,inner sep=0.5mm] {{{}}};'
                    .format(i, j, int(x[i, j])))

    lines.append(r'\node at(1.25,{}) {{$f(c,s,d)={}$}}'.format(
        internodespace * (max(m, n) - 1 - (max(m, n) + 1) / 2) + 1, int(obj)))

    lines.append(footer)
    f = open(path.join(VIS_DIR, fname), 'w')
    f.write("\n".join(lines))
    f.close()

    process = Popen(['lualatex', '-interaction=nonstopmode', fname],
                    stdout=DEVNULL, cwd="VIS_DIR")
    process.wait()


def lowerbound(sl, su, dl, du, C):
    m = len(sl)
    n = len(dl)

    model = G.Model()
    model.setParam('TimeLimit', 60)
    model.setAttr("ModelSense", 1)
    # model.setParam("NonConvex", 2)

    x = model.addVars(m, n, vtype=G.GRB.CONTINUOUS, lb=0, obj=C)
    s = model.addVars(m, lb=sl, ub=su)
    d = model.addVars(n, lb=dl, ub=du)

    model.update()

    for i in range(m):
        model.addConstr(sum(x[i, j] for j in range(n)) <= s[i])

    for j in range(n):
        model.addConstr(sum(x[i, j] for i in range(m)) == d[j])

    model.optimize()
    lx = np.array([[round(x[i, j].X) for j in range(n)] for i in range(m)])
    ls = np.array([sum(round(x[i, j].X) for j in range(n)) for i in range(m)])
    ld = np.array([sum(round(x[i, j].X) for i in range(m)) for j in range(n)])
    return model.objVal, lx, ls, ld


def upperbound(sl, su, dl, du, C):
    m = len(sl)
    n = len(dl)

    model = G.Model()
    model.setParam('TimeLimit', 60)
    model.setAttr("ModelSense", -1)
    # model.setParam("NonConvex", 2)

    x = model.addVars(m, n, vtype=G.GRB.CONTINUOUS, lb=0, obj=C)
    ind = model.addVars(m, n, vtype=G.GRB.BINARY)
    ind2 = model.addVars(m, vtype=G.GRB.BINARY)
    u = model.addVars(m, ub=0, lb=-G.GRB.INFINITY)
    v = model.addVars(n, lb=-G.GRB.INFINITY)

    model.update()

    for i in range(m):
        model.addConstr(sum(x[i, j] for j in range(n)) <= su[i])

    for j in range(n):
        model.addRange(sum(x[i, j] for i in range(m)), dl[j], du[j])

    for i in range(m):
        model.addGenConstrIndicator(ind2[i], True, u[i] == 0)
        model.addConstr(-sum(x[i, j]
                             for j in range(n)) + sl[i] <= ind2[i] * sl[i])
        for j in range(n):
            pass
            model.addConstr(u[i] + v[j] <= C[i][j])
            model.addConstr(x[i, j] <= ind[i, j] * min(su[i], du[j]))
            model.addGenConstrIndicator(ind[i, j], True,
                                        u[i] + v[j] == C[i][j])
            # model.addConstr((C[i][j] - u[i] - v[j]) * x[i, j] == 0)

    # model._stored_minute = False
    # model._terminated = False
    # model._one_minute_bound = 0
    # model._one_minute_obj = 0
    # model._time = 0

    model.update()

    model.optimize()
    # if model.status == 2:
    # print(model.objVal)
    # for i in range(m):
    # for j in range(n):
    # print(x[i, j].X)

    ux = np.array([[round(x[i, j].X) for j in range(n)] for i in range(m)])
    us = np.array([sum(round(x[i, j].X) for j in range(n)) for i in range(m)])
    ud = np.array([sum(round(x[i, j].X) for i in range(m)) for j in range(n)])
    return model.objVal, ux, us, ud


sizes = [[3, 5]]
count = [8]
# sizes = [[2, 3], [3, 5], [4, 6], [5, 10], [10, 10], [20, 20]]
# count = 10

import json

for size in sizes:
    for n in count:
        print(size, n)
        data = open(
            'data_xie/all/data{}x{}_{}.txt'.format(size[0], size[1], n + 1),
            'r').readlines()
        sl = json.loads(data[0])
        su = json.loads(data[1])
        dl = json.loads(data[2])
        du = json.loads(data[3])
        dl[4] = 75
        du[4] = 75
        sl[2] = 200
        C = json.loads("".join(data[4:]))
        lobjval, lx, ls, ld = lowerbound(sl, su, dl, du, C)
        uobjval, ux, us, ud = upperbound(sl, su, dl, du, C)
        visualize(lobjval, lx, ls, ld,
                  str(size[0]) + str(size[1]) + str(n) + 'l.tex')
        visualize(uobjval, ux, us, ud,
                  str(size[0]) + str(size[1]) + str(n) + 'u.tex')
