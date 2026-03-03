import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def ele_remove(node, bars, A):
    remobar = bars.copy()
    NN = len(node)
    NE = len(bars)
    dof = 2
    ndof = dof*NN
    old_area = []
    ranno = A.copy()
    # print(ranno)
    for i in range(NE):
        if (35 >= ranno[i] >= 0.09):
            ranno[i] = ranno[i]
        else:
            ranno[i] = 0
    # print("\n", ranno)

    for i in range(NN):
        # valid rows where ranno != 0
        valid_rows = bars[ranno != 0]
        row_numbers = np.where((ranno != 0) & (bars == i).any(axis=1))[0]

        # number of rows containing i
        nej = np.sum((valid_rows == i).any(axis=1))
        # print(f"i={i}, rows with nej={nej}")
        # print(row_numbers)

        if (nej == 0) and (i == 4 or i == 5 or i == 0 or i == 3):

            return 1e9

        elif (nej == 1) and (i == 4 or i == 5):
            return 1e9

        if i != 0 and i != 3:

            if nej == 1:
                ranno[row_numbers] = 0

            elif nej == 2 and i != 4 and i != 5:
                ranno[row_numbers] = 0

    bars = bars[ranno != 0]
    # print(bars)
    unique_vals = np.unique(bars)          # [5, 7, 10, 12]
    mapping = {old: new for new, old in enumerate(unique_vals)}
    n_bars = np.vectorize(lambda x: mapping[x], otypes=[int])(bars)
    flat = bars.flatten()
    # print(flat)

    # Remove duplicates and sort
    node_no = sorted(set(flat))
    # print(node_no)
    new_nodes = []
    for i in node_no:
        new_nodes.append(node[i])
    new_nodes = np.array(new_nodes)

    # print(new_nodes)

    p = np.zeros_like(new_nodes, dtype=float)
    coords_to_update = [4, 5]
    for coord in coords_to_update:
        # Find matching rows
        matches = np.where(new_nodes[:, 2] == coord)
        # Update those rows
        p[matches, 1] = -100000
        # print(matches)
    p = p[:, :2]

    support = np.zeros(len(new_nodes))
    coords_to_update = [0, 3]
    for coord in coords_to_update:
        # Find matching rows
        matches = np.where(new_nodes[:, 2] == coord)
        support[matches] = 1

    # delete the indicies attach to the node

    new_nodes = new_nodes[:, :2]

    ranno = ranno[ranno != 0]
    dofcon = np.ones_like(new_nodes).astype(int)
    for i in range(len(new_nodes)):
        if support[i] == 1:
            dofcon[i] = 0

    return new_nodes, n_bars, ranno, dofcon, p
