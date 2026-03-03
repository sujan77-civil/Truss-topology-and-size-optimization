import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import element_removal as er
import fem as fem
import firefly_size as fire
import grubler as gru
import positive_definite_matrix as posi
import weight as we
import ploting as pl


def constrain(A):
    q = 0.1
    E = 1e7
    com_ten = 20
    allow_dis = 2
    # define the node
    Node = np.array([
        [120, 240],
        [240, 240],
        [360, 240],

        [0, 120],
        [120, 120],
        [360, 120],
        [480, 120],

        [0, 0],
        [120, 0],
        [240, 0],
        [360, 0],
        [480, 0],
    ]).astype(float)

    # define elements
    Bars = np.array([
        [0, 1],
        [1, 2],

        [0, 2],

        [3, 4],
        [5, 6],

        [4, 5],

        [7, 8],
        [10, 11],

        [8, 9],
        [9, 10],

        [4, 0],
        [5, 2],

        [7, 3],
        [11, 6],

        [8, 4],
        [10, 5],

        [8, 0],
        [10, 2],

        [9, 1],

        [0, 9],
        [9, 2],

        [1, 10],
        [8, 1],

        [1, 5],
        [4, 1],

        [1, 6],
        [3, 1],

        [2, 11],
        [7, 0],

        [2, 6],
        [3, 0],

        [3, 8],
        [10, 6],

        [3, 9],
        [9, 6],

        [4, 9],
        [9, 5],

        [5, 11],
        [7, 4],
    ])


# generation of the ground structure
    res = er.ele_remove(Node, Bars, A)

    if isinstance(res, tuple):
        node, bars, A, dofcon, p, restrain = res

    else:
        return res, None, None, None


# check for grublers criteria

    if gru.grubler(node, bars) == False:
        return 1e8, None, None, None


# check for positive stiffness matrix

    if posi.is_pos_def(node, bars, dofcon, p, A) == False:
        return 1e7, None, None, None

# check the deflection and stress

    return fem.truss_analysis(node, bars, dofcon, p, A, restrain)
