import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import penalty_fun as pf


def fire_fly(w_cal, LB, UB, Dim, MaxT, Pop_size,  gamma=1, beta0=1, alpha=0.5, alpha_damp=0.97):

    # initialize best solution
    Best_sol = {"area": None, "weight": np.inf, "bars": None, "new area": None}

    # store best fitness
    Best_weight = np.zeros(MaxT)

    # calculate dmax
    dmax = np.sqrt(Dim)*np.sum((UB-LB)**2)

    # initialize firefly solution
    fireflies = [
        {"area": np.random.uniform(LB, UB, Dim),
         "weight": None, "bars": None, "new area": None}
        for _ in range(Pop_size)
    ]

    # calculate fitness value
    for i in range(Pop_size):
        weight, bars, node, new_area = pf.constrain(fireflies[i]["area"])
        fireflies[i]["weight"] = weight
        fireflies[i]["bars"] = bars
        fireflies[i]["node"] = node
        fireflies[i]["new area"] = new_area

    # check infinite cost
    if any(not np.isfinite(fireflies["weight"]) for fireflies in fireflies):
        print("solution have infinite weight")
        return Best_sol, Best_weight

    convo = []

    # firefly main loops starts now
    for it in range(MaxT):
        New_pop = [{"area": None, "weight": None, "bars": None, "node": None, "new area": None}
                   for _ in range(Pop_size)]

        for i in range(Pop_size):
            for j in range(Pop_size):

                # comparing the brightness of firefies i and j
                if fireflies[j]["weight"] < fireflies[i]["weight"]:

                    # finding the position of firefly j from i
                    rij = np.linalg.norm(
                        fireflies[i]["area"]-fireflies[j]["area"])/dmax

                    # changing the brightness value
                    beta = beta0*np.exp(-gamma*rij**2)

                    # determining the randomization factor
                    e = alpha*(np.random.rand(Dim)-0.5)*(UB-LB)

                    # fireflies is attracted to new fireflies
                    New_sol = {"area": fireflies[i]["area"]+beta*(
                        fireflies[j]["area"]-fireflies[i]["area"])+e, "weight": None, "bars": None, "node": None, "new area": None}
                    # New_sol["area"] = np.maximum(New_sol["area"], LB)
                    # New_sol["area"] = np.minimum(New_sol["area"], UB)
                    weight, bars, node, new_area = pf.constrain(
                        New_sol["area"])
                    New_sol["weight"] = weight
                    New_sol["bars"] = bars
                    New_sol["node"] = node
                    New_sol["new area"] = new_area

                    # fireflis transfer the position according tho brightness
                    if New_sol["weight"] < fireflies[i]["weight"]:
                        fireflies[i] = New_sol

                        # choosing the best fireflies among
                        if fireflies[i]["weight"] < Best_sol["weight"]:
                            Best_sol = fireflies[i].copy()

        # merge the population
        pop = sorted([individual for individual in fireflies +
                     New_pop if individual["weight"] is not None], key=lambda x: x["weight"])
        pop = pop[:Pop_size]

        # sort population
        fireflies = sorted(pop, key=lambda x: x["weight"])

        # damp mutation cofficient
        alpha *= alpha_damp

        # store best solution
        Best_weight[it] = Best_sol["weight"]

        # save data for the coversion plot
        convo.append({"iteration": it+1, "weight": Best_weight[it]})

        # display iteration wize solution
        print(f"iteration{it+1}:best weight ={Best_weight[it]}")

        # display best solution
        # print(
        #     f"best solution at it {it+1}:{Best_sol['area']}(weight:{Best_sol['weight']}(node:{Best_sol['node']}(bars:{Best_sol['bars']}  )")

    return Best_sol, Best_weight, convo
