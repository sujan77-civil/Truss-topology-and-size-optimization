import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import element_removal as er
import fem as fem
import grubler as gru
import positive_definite_matrix as posi


def node_U(node_O):
    node = np.zeros((12, 2))
    sign = np.array([
        [-1, 1],
        [0, 0],
        [1, 1],
        [-1, 1],
        [-1, 1],
        [1, 1],
        [1, 1],], dtype=object)
    for i in range(12):
        if i == 0:
            for j in range(2):
                node[i, j] = node_O[0, j]*sign[i][j]

        elif i == 1:
            node[i] = node_O[1]

        elif i == 2:
            for j in range(2):
                node[i, j] = node_O[0, j]*sign[i][j]

        if i == 3:
            for j in range(2):
                node[i, j] = node_O[2, j]*sign[i][j]

        if i == 4:
            for j in range(2):
                node[i, j] = node_O[3, j]*sign[i][j]

        if i == 5:
            for j in range(2):
                node[i, j] = node_O[3, j]*sign[i][j]

        if i == 6:
            for j in range(2):
                node[i, j] = node_O[2, j]*sign[i][j]

        if i == 7:
            node[i] = [-240, 0]

        if i == 8:
            node[i] = [-120, 0]

        if i == 9:
            node[i] = [0, 0]

        if i == 11:
            node[i] = [240, 0]

        if i == 10:
            node[i] = [120, 0]

    return node


def neg_node(node):
    for i in range(len(node)):
        if node[i, 1] < 0:
            return False


def constrain(A, node_up):
    q = 0.1
    E = 1e7
    com_ten = 20
    allow_dis = 2
    # define the node
    if neg_node(node_up) == 0:
        return 1e8, None, None, None

    Node = node_U(node_up)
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
