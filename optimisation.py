from dataclasses import dataclass
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.sparse import coo_matrix

@dataclass
class Parameters:
    # Number of assets and time horizon
    num_assets: int
    time_horizon: int

    # CAPEX constraint
    C_CAPEX: float

    # Defined with __post_init__
    b: np.ndarray
    cost: np.ndarray
    L: np.ndarray
    U: np.ndarray
    holding_time: np.ndarray
    x_initial: np.ndarray

def generate_parameters(num_assets: int, time_horizon: int, min_hold: int, seed_number = 100) -> Parameters:
    # CAPEX constraint
    C_CAPEX: float = 200.0

    #Minimum holding
    holding_time = np.ones(num_assets) * min_hold

    #initial positions
    x_initial = np.ones(num_assets) * 0.5  # Initialize with zeros or any other desired initial positions

    #Randomly generated expected returns and costs for each asset at each time period
    rng = np.random.default_rng(seed_number)
    b = rng.uniform(-10, 10, size=(num_assets, time_horizon + 1))
    cost = rng.uniform(0, 10, size=(num_assets, time_horizon + 1))

    #Upper/Lower bound
    L = rng.uniform(0, 0.5, size=(num_assets, time_horizon))
    U = rng.uniform(0.5, 1.0, size=(num_assets, time_horizon))

    #combine initial positions with upper/lower bounds so total time periods will be time_horizon + 1
    L = np.concatenate((x_initial[:, None], L), axis=1)
    U = np.concatenate((x_initial[:, None], U), axis=1)

    return Parameters(
        num_assets = num_assets, 
        time_horizon = time_horizon + 1,  # +1 to account for the initial positions
        C_CAPEX = C_CAPEX,
        b = b,
        cost = cost,
        L = L,
        U = U,
        holding_time = holding_time,
        x_initial = x_initial)

#Deterministic Equivalent Formulation
def det_ef_opt(parameters: Parameters, bpp = False, tighterM = False, vb = False):
    """
    This function performs the optimisation in the sample problem.

    Input:
    parameters (dataclass): A dataclass containing all the necessary parameters for the optimization, including:
        - num_assets: Number of assets in the problem.
        - time_horizon: Time horizon of the problem.
        - b: A 2D array of shape (num_assets, time_horizon) representing the expected returns for each asset at each time period.
        - cost: A 2D array of shape (num_assets, time_horizon) representing the costs associated with each asset at each time period.
        - C_CAPEX: A scalar representing the capital expenditure constraint.
        - U: A 2D array of shape (num_assets, time_horizon) representing the upper bounds for each asset at each time period.
        - L: A 2D array of shape (num_assets, time_horizon) representing the lower bounds for each asset at each time period.
        - holding_time: A 1D array of shape (num_assets,) representing the minimum holding time for each asset.
        - x_initial: A 1D array of shape (num_assets,) representing the initial positions for each asset.
    bpp (bool): Enable/disable bound preprocessing.
    tighterM (bool): Enable/disable tighter big M constraints.
    vb (bool): Enable/disable variable bounds.
        

    Returns:
    dict: A dictionary containing the optimization results, including:
        - objective_value: The optimal value of the objective function.
        - runtime: The time taken to solve the optimization problem.
        - decision_variables: A dictionary of decision variable names and their optimal values.
    """

    time_horizon = parameters.U.shape[1]  # U is a 2D array with shape (num_assets, time_horizon)
    num_assets = len(parameters.U)  # Number of assets

    print(f"Number of assets: {num_assets}, Time horizon: {time_horizon}")
    print(f"Bound Preprocessing: {bpp}, Tighter M: {tighterM}, Variable Bounds: {vb}")

    m = gp.Model("Deterministic_Equivalent_Optimization")

    #Create decision variables for each asset, time period, and scenario
    x = m.addVars(num_assets, time_horizon, vtype = GRB.CONTINUOUS, name = "x")

    #Objective function
    m.setObjective(gp.quicksum(parameters.b[j, t] * x[j, t] for j in range(num_assets) for t in range(time_horizon)), GRB.MAXIMIZE)

    #Constraints
    #CAPEX Constraint
    for t in range(time_horizon):
        m.addConstr(
            gp.quicksum(parameters.cost[j, t] * x[j, t] for j in range(num_assets)) <= parameters.C_CAPEX, name=f"CAPEX_constraint_{t}")

    #Auxiliary Binary Variables for Investment and Divestment
    delta = m.addVars(num_assets, time_horizon, vtype=GRB.BINARY, name="delta")

    if bpp is True:
        #bound preprocess routine
        u, l = bound_preprocess(parameters)
    else:
        u = parameters.U
        l = parameters.L

    if tighterM is True or vb is True:

        alpha_u = np.array([[alpha_U(j, s, parameters) for s in range(time_horizon)] for j in range(num_assets)])
        alpha_l = np.array([[alpha_L(j, s, parameters) for s in range(time_horizon)] for j in range(num_assets)])
        beta_u = np.array([[beta_U(j, s, parameters) for s in range(time_horizon)] for j in range(num_assets)])
        beta_l = np.array([[beta_L(j, s, parameters) for s in range(time_horizon)] for j in range(num_assets)])

        #Variable bounds
        if vb is True:
            #Tighter Upper and Lower Bounds for Decision Variables
            for j in range(num_assets):
                for t in range(1, time_horizon):
                    #Upper Bound Constraint
                    m.addConstr(x[j, t] <= beta_u[j, t - int(parameters.holding_time[j]) - 1] 
                            + gp.quicksum((alpha_u[j, s] - beta_u[j, t - int(parameters.holding_time[j]) - 1])*delta[j, s] for s in range(max(1, t - int(parameters.holding_time[j])), t + 1))
                            , name=f"upper_bound_{j}_{t}")

                    m.addConstr(x[j, t] >= beta_l[j, t - int(parameters.holding_time[j]) - 1]
                                + gp.quicksum((alpha_l[j, s] - beta_l[j, t - int(parameters.holding_time[j]) - 1])*delta[j, s] for s in range(max(0, t - int(parameters.holding_time[j])), t + 1))
                                , name=f"lower_bound_{j}_{t}")

        #Tighter M
        if tighterM is True:
            #Tighter Big-M Constraints for Investment and Divestment
            for j in range(num_assets):
                m.addConstr(x[j, 0] - parameters.x_initial[j] <= (alpha_u[j, 0] - parameters.x_initial[j]) * delta[j, 0], name=f"bigM_invest_{j}_0")
                m.addConstr(parameters.x_initial[j] - x[j, 0] <= (parameters.x_initial[j] - alpha_l[j, 0]) * delta[j, 0], name=f"bigM_divest_{j}_0")

                for t in range(1, time_horizon):
                    m.addConstr(x[j, t] - x[j, t - 1] <= (alpha_u[j, t] - alpha_l[j, t - int(parameters.holding_time[j]) - 1]) * delta[j, t], name=f"bigM_invest_{j}_{t}")
                    m.addConstr(x[j, t - 1] - x[j, t] <= (alpha_u[j, t - int(parameters.holding_time[j]) - 1] - alpha_l[j, t]) * delta[j, t], name=f"bigM_divest_{j}_{t}")

    if vb is False:
        #Upper and Lower Bounds for Decision Variables
        for j in range(num_assets):
            for t in range(time_horizon):
                x[j, t].lb = l[j, t]
                x[j, t].ub = u[j, t]

    if tighterM is False:
        for j in range(num_assets):
            #Use initial positions for the first time period to set the big-M constraints
            m.addConstr(x[j, 0] - parameters.x_initial[j] <= (u[j, 0] - parameters.x_initial[j]) * delta[j, 0], name=f"bigM_invest_{j}_0")
            m.addConstr(parameters.x_initial[j] - x[j, 0] <= (parameters.x_initial[j] - l[j, 0]) * delta[j, 0], name=f"bigM_divest_{j}_0")


            for t in range(1, time_horizon):
                m.addConstr(x[j, t] - x[j, t - 1] <= (u[j, t] - l[j, t - 1]) * delta[j, t], name=f"bigM_invest_{j}_{t}")
                m.addConstr(x[j, t - 1] - x[j, t] <= (u[j, t - 1] - l[j, t]) * delta[j, t], name=f"bigM_divest_{j}_{t}")

    #Asset Holding Constraints: Ensure that if an asset is invested/divested, action cannot be taken until h years have passed.
    for j in range(num_assets):
        for t in range(time_horizon - int(parameters.holding_time[j])):
            m.addConstr(
                gp.quicksum(
                    delta[j, s] for s in range(t, t + int(parameters.holding_time[j]) + 1)
                ) <= 1,
                name=f"holding_constraint_{j}_{t}"
            )

    #LP relaxation copy
    m.update()
    lp = m.copy()
    lp = lp.relax()
    lp.Params.OutputFlag = 0
    lp.Params.Presolve = 0
    lp.optimize()
    lp_bound = lp.ObjVal if lp.Status == GRB.OPTIMAL else None
    lp.dispose()

    #Optimize the model
    m.Params.Presolve = -1
    m.optimize()

    #Check if the optimization was successful (edit later to return more information)
    if m.status == GRB.OPTIMAL:
        solution = {
            "status": m.status,
            "objective_value": m.objVal,
            "runtime": m.Runtime,
            "decision_variables": {var.varName: var.x for var in m.getVars()},
            "lp_bound": lp_bound,
            "node_count": m.NodeCount
        }

        return solution
    else:
        return {"status": m.status}

def alpha_U(j, s, parameters):
    alpha = min(parameters.U[j, t] for t in range(max(0, s), min(parameters.time_horizon, s + int(parameters.holding_time[j]) + 1)))
    return alpha

def alpha_L(j, s, parameters):
    alpha = max(parameters.L[j, t] for t in range(max(0, s), min(parameters.time_horizon, s + int(parameters.holding_time[j]) + 1)))
    return alpha

def beta_U(j, s, parameters):
    beta = min(parameters.U[j, t] for t in range(max(0, s), min(parameters.time_horizon, s + int(parameters.holding_time[j]) + 2)))
    return beta

def beta_L(j, s, parameters):
    beta = max(parameters.L[j, t] for t in range(max(0, s), min(parameters.time_horizon, s + int(parameters.holding_time[j]) + 2)))
    return beta

def bound_preprocess(parameters):
    """
    This function preprocesses the upper and lower bounds for each asset at each time period.

    Parameters:
    parameters (dataclass): A dataclass containing all the necessary parameters for the optimization, including:
        - U: A 2D array of shape (num_assets, time_horizon) representing the upper bounds for each asset at each time period.
        - L: A 2D array of shape (num_assets, time_horizon) representing the lower bounds for each asset at each time period.
        - holding_time: A 1D array of shape (num_assets,) representing the minimum holding time for each asset.
    """

    u = parameters.U.copy()
    l = parameters.L.copy()
    h = parameters.holding_time

    time_horizon = parameters.U.shape[1]  # U is a 2D array with shape (num_assets, time_horizon)
    num_assets = len(parameters.U)

    for j in range(num_assets):
        for t in range(1, time_horizon - 1):
            alpha = min(u[j, s] for s in range(t + 1, min(time_horizon, t + int(h[j]) + 1)))
            replacement = max(u[j, t-1], alpha)
            if u[j, t] > replacement:
                u[j, t] = replacement

            beta = max(l[j, s] for s in range(t + 1, min(time_horizon, t + int(h[j]) + 1)))
            replacement = min(l[j, t-1], beta)
            if l[j, t] < replacement:
                l[j, t] = replacement

    return u, l

def plot_bounds(u, l, asset_idx=0, holding_time=None):
    """
    Plot upper and lower bounds for a single asset.

    Parameters
    ----------
    u: A 2D array upper bounds with shape (num_assets, time_horizon).
    l: A 2D array lower bounds with shape (num_assets, time_horizon).
    asset_idx: int index of the asset to plot.
    holding_time: int, the holding time for the asset.

    Returns
    -------
    fig, ax: Matplotlib figure and axis objects.
    """
    if u.shape != l.shape:
        raise ValueError("u and l must have the same shape.")

    if u.ndim != 2:
        raise ValueError("u and l must be 2D arrays.")

    if not 0 <= asset_idx < u.shape[0]:
        raise IndexError("asset_idx is out of range.")


    T = u.shape[1]
    x = np.arange(0, T)

    fig, ax = plt.subplots(figsize=(10, 4), layout = "constrained")

    ax.step(x, u[asset_idx], label="Upper bound", color="red", linewidth = 1, where = "post")
    ax.step(x, l[asset_idx], label="Lower bound", color="blue", linewidth = 1, where = "post")
    ax.fill_between(x, l[asset_idx], u[asset_idx], alpha=0.25, step = "post")

    ax.set_ylim(0, 1)
    ax.set_xlabel("Time")
    ax.set_ylabel("Position")
    if holding_time is None:
        ax.set_title(f"Upper and Lower Bounds for Asset {asset_idx}")
    else:
        ax.set_title(f"Upper and Lower Bounds for Asset {asset_idx} with h = {int(holding_time[asset_idx])}")
    ax.legend(loc = "center left", bbox_to_anchor=(1, 0.5), frameon = False)
    ax.grid(alpha=0.3)

    return fig, ax

###debug delete after fixed
def compare_solutions(result, result_preprocessed, tol=1e-6):
    x1 = result["decision_variables"]
    x2 = result_preprocessed["decision_variables"]

    # Align variables by name, including variables missing from either model
    df = pd.DataFrame({
        "original": pd.Series(x1, dtype=float),
        "preprocessed": pd.Series(x2, dtype=float),
    })

    df["difference"] = df["original"] - df["preprocessed"]
    df["abs_difference"] = df["difference"].abs()

    # Identify missing variables separately
    df["missing_in_original"] = df["original"].isna()
    df["missing_in_preprocessed"] = df["preprocessed"].isna()

    # Only compare numerical values where both exist
    df["different"] = (
        (df["abs_difference"] > tol)
        | df["missing_in_original"]
        | df["missing_in_preprocessed"]
    )

    differences = df[df["different"]].sort_values(
        "abs_difference", ascending=False, na_position="last"
    )

    print("Objective values:")
    print(f"Original:     {result['objective_value']}")
    print(f"Preprocessed: {result_preprocessed['objective_value']}")

    print(f"\nTotal variables (union): {len(df)}")
    print(f"Different variables:     {len(differences)}")
    print(f"Missing in original:     {df['missing_in_original'].sum()}")
    print(f"Missing in preprocessed: {df['missing_in_preprocessed'].sum()}")
    print(f"Max absolute difference: {df['abs_difference'].max()}")

    return differences, df
#################

if __name__ == "__main__":
    # import time

    # volume = [0]
    # for h in range(1, 100):
    #     params = generate_parameters(num_assets=40, time_horizon=100, min_hold=h, seed_number=100)
    #     new_U, new_L = bound_preprocess(params)

    #     U_diff = params.U[0, :] - new_U[0, :]
    #     L_diff = new_L[0, :] - params.L[0, :]

    #     volume_reduced = np.sum(U_diff) + np.sum(L_diff)
    #     volume.append(volume_reduced)

    # h = np.arange(len(volume))  # 0, 1, ..., 99

    # fig, ax = plt.subplots(figsize=(10, 4))
    # ax.plot(h, volume, linewidth = 2, marker="o", markersize=3, color="blue")
    # ax.set_xlim(0, 99)
    # ax.set_xlabel("Minimum Holding Time (h)")
    # ax.set_ylabel("Total volume reduced")
    # ax.set_title("Volume Reduced Through Preprocessing Routine Plotted Against Minimum Holding Time")
    # ax.grid(alpha=0.3)
    # plt.show()


    #run optimisation and track runtime

    params = generate_parameters(num_assets=40, time_horizon=100, min_hold=5, seed_number=100)
    
    # full_runtime_timer_start = time.time()
    # result = det_ef_opt(params)
    # full_runtime_timer_end = time.time()

    # model_building_time = full_runtime_timer_end - full_runtime_timer_start - result['runtime']

    # #For tracking objective function value
    # print(f"Objective Value: {result['objective_value']}")
    # print(f"Runtime: {result['runtime']} seconds")
    # print(f"Model Building Time: {model_building_time} seconds")

    #plot bounds for the first asset without preprocessing
    fig, ax = plot_bounds(params.U, params.L, asset_idx=0)
    plt.show()

    new_U, new_L = bound_preprocess(params)
    fig, ax = plot_bounds(new_U, new_L, asset_idx=0, holding_time=params.holding_time)
    plt.show()

    #run optimisation with the bound preprocess procedure and track runtime
    
    # full_runtime_timer_start2 = time.time()
    # result_preprocessed = det_ef_opt(params, bpp = True)
    # full_runtime_timer_end2 = time.time()
    
    # model_building_time = full_runtime_timer_end2 - full_runtime_timer_start2 - result_preprocessed['runtime']
    
    # #For tracking objective function value
    # print(f"Objective Value: {result_preprocessed['objective_value']}")
    # print(f"Runtime: {result_preprocessed['runtime']} seconds")
    # print(f"Model Building Time: {model_building_time} seconds")

    #debug in case to compare the optimisation output with and without the bound preprocess procedure
    #if correct difference should be zero and no missing variables
    #differences, comparison = compare_solutions(
    #    result,
    #    result_preprocessed
    #)

    #print(differences.to_string())