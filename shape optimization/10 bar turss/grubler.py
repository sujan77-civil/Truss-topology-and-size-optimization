import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def grubler(node, bars):
    NN = len(node)
    NE = len(bars)
    gru = 2*NN-NE-4
    if (gru > 0):
        return False
    else:
        return True
