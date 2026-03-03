
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import weight as W
import positive_definite_matrix as pd
E = 1e7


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

    # print("\n the forces are", N)
    # # print(R)
    # print("\n the deflection are", u)

    return W.w_cal(node, bars, A, q=0.1), bars.flatten(), node.flatten(), A
