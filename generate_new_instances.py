import numpy as np

def new_instance(m, n,
                 strategy="upper_two_times_lower",
                 distribution="integer_uniform",
                 C_range=(10,80),
                 balanced_supplies_demands=True,
                 supply_demand_multiplier=5,
                 numpy_random_seed=None,
                 supply_demand_range=(10,30)
                 ):
    """
    Docstring for new_instance

    :param m: number of supply nodes
    :param n: number of demand nodes
    :param strategy: "upper_two_times_lower" -- upper bound of a supply/demand is two times its lower bound
    :param distribution: "integer_uniform" -- integer uniform distribution between given ranges
    :param C_range: tuple, range for cost matrix C values
    :param balanced_supplies_demands: whether to generate balanced sums of lower and upper bounds of supplies and demands
    :param supply_demand_multiplier: multiplier for total supply/demand when generating balanced instances
    :param supply_demand_range: tuple, range for lower bounds of supplies and demands
    :param numpy_random_seed: random seed for numpy
    """
    if numpy_random_seed is not None:
        np.random.seed(numpy_random_seed)

    if not distribution == "integer_uniform":
        raise ValueError("Currently only 'integer_uniform' distribution is supported.")

    if not strategy == "upper_two_times_lower":
        raise ValueError("Currently only 'upper_two_times_lower' strategy is supported.")

    # Generate cost matrix C
    C = np.random.randint(C_range[0], C_range[1]+1, size=(m,n)).tolist()

    sl = np.random.randint(supply_demand_range[0], supply_demand_range[1]+1, size=m)
    dl = np.random.randint(supply_demand_range[0], supply_demand_range[1]+1, size=n)


    if balanced_supplies_demands:
        SL = sum(sl)
        DL = sum(dl)
        total = max(SL, DL)
        sl = sl * total // SL
        dl = dl * total // DL
        SL = sum(sl)
        DL = sum(dl)
        if SL < DL:
            difference = DL - SL
            for i in range(difference):
                sl[i % m] += 1
        elif DL < SL:
            difference = SL - DL
            for i in range(difference):
                dl[i % n] += 1
    su = (sl * 2 * supply_demand_multiplier).tolist()
    du = (dl * 2 * supply_demand_multiplier).tolist()
    sl = (sl * supply_demand_multiplier).tolist()
    dl = (dl * supply_demand_multiplier).tolist()
    return sl, su, dl, du, C

def generate_instance_set(directory=".", num_instances=10, m=5, n=5, **kwargs):
    """
    Generate a set of instances and save them to files.

    :param directory: directory to save the instances
    :param num_instances: number of instances to generate
    :param m: number of supply nodes
    :param n: number of demand nodes
    :param kwargs: additional arguments for new_instance function
    """
    import os
    if not os.path.exists(directory):
        os.makedirs(directory)

    for i in range(num_instances):
        sl, su, dl, du, C = new_instance(m, n, **kwargs)
        instance_filename = os.path.join(directory, f"instance_{m}x{n}_{i+1}.txt")
        with open(instance_filename, "w") as f:
            f.write(str(sl) + "\n")
            f.write(str(su) + "\n")
            f.write(str(dl) + "\n")
            f.write(str(du) + "\n")
            f.write(str(C) + "\n")