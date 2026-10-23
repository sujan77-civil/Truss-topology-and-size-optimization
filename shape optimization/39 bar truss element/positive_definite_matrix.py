import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

E = 1e7


def is_pos_def(node, bars, dofcon, p, A):
    NN = len(node)
    NE = len(bars)
    dof = 2
    ndof = dof*NN
    node = node[:, :2]
    bars = bars[:, :2]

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
    # K = np.array(K)+1e-12

    freeDOF = dofcon.flatten().nonzero()[0]
    supportDOF = (dofcon.flatten() == 0).nonzero()[0]
    kff = K[np.ix_(freeDOF, freeDOF)]
    kfr = K[np.ix_(freeDOF, supportDOF)]
    krf = kfr.T
    krr = K[np.ix_(supportDOF, supportDOF)]

    try:
        # Attempt Cholesky decomposition
        np.linalg.cholesky(kff)
        # print(K)
        return True
    except np.linalg.LinAlgError:
        return False


def safe_solve(kff, pf):
    try:
        # Attempt to solve
        uf = np.linalg.solve(kff, pf)
        return uf
    except np.linalg.LinAlgError:
        # Singular matrix detected
        # print("⚠️ Singular stiffness matrix detected. Check constraints or geometry.")
        return None
