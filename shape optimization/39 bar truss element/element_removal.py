import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def area(A):
    # Define group sizes for each index
    group_sizes = [2, 1, 2, 1, 2, 2, 2, 2, 2,
                   2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]

    # Create groups using list comprehension
    groups = [np.full(size, A[i]) for i, size in enumerate(group_sizes)]

    # Concatenate all groups into one array
    return np.concatenate(groups)


def ele_remove(node, bars, Area):
    A = area(Area)
    # print(A)s
    remobar = bars.copy()
    NN = len(node)
    NE = len(bars)
    ranno = A.copy()
    # print(ranno)
    for i in range(NE):
        if (2.25 >= ranno[i] >= 0.05):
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

        if (nej == 0) and (i == 7 or i == 8 or i == 9 or i == 10 or i == 11):

            return 1e9

        elif (nej == 1) and (i == 8 or i == 9 or i == 10):
            return 1e9

        if i != 7 and i != 11:

            if nej == 1:
                ranno[row_numbers] = 0

            elif nej == 2 and i != 8 and i != 9 and i != 10:
                ranno[row_numbers] = 0

    bars = bars[ranno != 0]
    unique_vals = np.unique(bars)
    mapping = {old: new for new, old in enumerate(unique_vals)}
    n_bars = np.vectorize(lambda x: mapping[x], otypes=[int])(bars)
    flat = bars.flatten()

    # Remove duplicates and sort
    node_no = sorted(set(flat))
    # print(node_no)
    new_nodes = []
    for i in node_no:
        new_nodes.append(node[i])
    new_nodes = np.array(new_nodes)

    # print(new_nodes)

    p = np.zeros_like(new_nodes)
    coords_to_update = [[-120, 0], [120, 0], [0, 0]]
    for coord in coords_to_update:
        # Find matching rows
        matches = np.where((new_nodes == coord).all(axis=1))[0]
        # Update those rows
        p[matches, 1] = -20000

    dofcon = np.ones_like(new_nodes).astype(int)
    coords_to_update = [[-240, 0]]
    for coord in coords_to_update:
        # Find matching rows
        matches = np.where((new_nodes == coord).all(axis=1))[0]
        # Update those rows
        dofcon[matches, :] = 0

    coords_to_update = [[240, 0]]
    for coord in coords_to_update:
        # Find matching rows
        matches = np.where((new_nodes == coord).all(axis=1))[0]
        # Update those rows
        dofcon[matches, 1] = 0

    coords_to_update = [node[0], node[1], node[2]]
    missing_count = 0

    for coord in coords_to_update:
        matches = np.where((new_nodes == coord).all(axis=1))[0]
        if matches.size == 0:
            missing_count += 1
    # If ALL nodes are absent
    if missing_count == len(coords_to_update):
        return 1e9

    ranno = ranno[ranno != 0]
    restrain = (dofcon == 0).sum()
    res = restrain.copy()

    return new_nodes, n_bars, ranno, dofcon, p, res
