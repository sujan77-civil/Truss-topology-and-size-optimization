import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def w_cal(node, bars, A, q=0.1):
    """
    node : (N x 2) coordinates in inches
    bars : (NE x 2) connectivity
    A    : (NE) areas in in^2
    q    : density in lb/in^3   (your 'q')
    """

    W = 0.0
    for i, (n1, n2) in enumerate(bars):
        x1, y1 = node[n1]
        x2, y2 = node[n2]
        L = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)   # inches
        W += A[i] * L * q   # lb
    return W
