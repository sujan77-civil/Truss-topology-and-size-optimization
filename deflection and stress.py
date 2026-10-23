import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

bars = [0, 1, 1, 2, 5, 6, 8, 9, 6, 7, 7, 8, 5, 3, 9, 4, 6, 0,
        8, 2, 7, 1, 0, 7, 7, 2, 1, 4, 3, 1, 2, 4, 3, 0, 3, 6, 8, 4]
nodes = [120., 240., 240., 240., 360., 240.,  0., 120., 480.,
         120., 0., 0., 120.,  0., 240.,  0., 360.,  0., 480.,   0.]
A = [0.84426103, 2.88858262,  3.53056328, 3.27937163, 0.05,      0.78893474,
     3.05291708, 1.5,        1.55484976,  0.21106526,  0.15573897, 0.47195626,
     - 0.22752322, - 1.19054726, 0.17412146, - 0.90711719, 0.89547405, 1.11572221,
     - 0.59394298,  3.45081375, 1.88464408]
new_nodes = nodes.reshape(20, 2)
Bars = bars.reshape(9, 2)


p = np.zeros_like(new_nodes)
coords_to_update = [[120, 0], [240, 0], [360, 0]]
for coord in coords_to_update:
    # Find matching rows
    matches = np.where((new_nodes == coord).all(axis=1))[0]
    # Update those rows
    p[matches, 1] = -20000

dofcon = np.ones_like(new_nodes).astype(int)
coords_to_update = [[0, 0]]
for coord in coords_to_update:
    # Find matching rows
    matches = np.where((new_nodes == coord).all(axis=1))[0]
    # Update those rows
    dofcon[matches, :] = 0

coords_to_update = [[480, 0]]
for coord in coords_to_update:
    # Find matching rows
    matches = np.where((new_nodes == coord).all(axis=1))[0]
    # Update those rows
    dofcon[matches, 1] = 0

coords_to_update = [[120, 240]]
for coord in coords_to_update:
    matches = np.where((new_nodes == coord).all(axis=1))[0]

restrain = (dofcon == 0).sum()
res = restrain.copy()

# return new_nodes, n_bars, ranno, dofcon, p, res


def truss_analysis(node, bars, dofcon, p, A, restrain):
    ur = np.zeros(restrain, dtype=float)
    # ur = [0, 0, 0, 0]
    NN = len(node)
    NE = len(bars)
    dof = 2
    ndof = dof*NN

    # structural analysis
    d = node[bars[:, 1], :]-node[bars[:, 0], :]
    l = np.sqrt((d**2).sum(axis=1))
    angle = d.T/l
    a = np.concatenate((-angle.T, angle.T), axis=1)
    K = np.zeros([ndof, ndof])
    for k in range(NE):
        aux = 2*bars[k, :]
        index = np.r_[aux[0]:aux[0]+2, aux[1]:aux[1]+2]
        # local stifness
        ES = np.dot(a[k][np.newaxis].T*E*A[k], a[k][np.newaxis])/l[k]
        K[np.ix_(index, index)] = K[np.ix_(index, index)] + ES
    freeDOF = (dofcon.flatten() == 1).nonzero()[0]
    supportDOF = (dofcon.flatten() == 0).nonzero()[0]
    kff = K[np.ix_(freeDOF, freeDOF)]
    pf = p.flatten()[freeDOF]

    # uf = np.linalg.solve(kff, pf)
    uf = pd.safe_solve(kff, pf)
    if uf is None:
        return 10e7, None, None, None

    # Complete displacement field
    u = np.zeros(ndof)
    u[freeDOF] = uf
    u[supportDOF] = 0  # All fixed DOFs = 0 displacement
    u = u.reshape(NN, dof)

    U = np.concatenate((u[bars[:, 0]], u[bars[:, 1]]), axis=1)
    N = E/l[:]*(a[:]*U[:]).sum(axis=1)
    # R = (krf[:]*uf).sum(axis=1)+(krr[:]*ur).sum(axis=1)
    # R = R.reshape(2, dof)
    # print("\n the forces are", N)
    # # print(R)
    # print("\n the deflection are", u)
# check for displacement
    if (u < -2).any() or (u > 2).any():
        return 1e6, bars.flatten(), node.flatten(), A
# check for compressive and tensile stress
    if (N < -20000).any() or (N > 20000).any():
        return 1e5, bars.flatten(), node.flatten(), A

    print("\n the forces are", N)
    # print(R)
    print("\n the deflection are", u)


truss_analysis(new_nodes, Bars, dofcon, p, A, restrain)
