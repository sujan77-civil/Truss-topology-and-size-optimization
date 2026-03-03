import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import element_removal as er
import finite_element as fem
import firefly_size as fire
import grubler as gru
import positive_definite_matrix as posi
import weight as we
import ploting as pl


def constrain(A):
    q = 0.1
    E = 1e7
    com_ten = 25
    allow_dis = 2
    # define the node
    Node = np.array([
        [0, 360],
        [360, 360],
        [720, 360],
        [0, 0],
        [360, 0],
        [720, 0],
    ]).astype(float)

    # define elements
    Bars = np.array([
        [0, 1],
        [1, 2],
        [3, 4],
        [4, 5],

        [4, 1],
        [5, 2],

        [0, 4],
        [3, 1],
        [1, 5],
        [4, 2],
    ])


# generation of the ground structure
    res = er.ele_remove(Node, Bars, A)

    if isinstance(res, tuple):
        node, bars, A, dofcon, p = res

    else:
        return res, None, None, None


# check for grublers criteria

    if gru.grubler(node, bars) == False:
        return 1e8, None, None, None


# check for positive stiffness matrix

    if posi.is_pos_def(node, bars, dofcon, p, A) == False:
        return 1e7, None, None, None

# check the deflection and stress

    return fem.truss_analysis(node, bars, dofcon, p, A)
