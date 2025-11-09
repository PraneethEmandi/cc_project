import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

# --- Simulation Parameters (from Paper Table II) ---
# Using values for 17:00hr as an example
TOTAL_CAPACITY = 5100
CAP_LEO = TOTAL_CAPACITY * 0.20
CAP_MEO = TOTAL_CAPACITY * 0.40
CAP_GEO = TOTAL_CAPACITY * 0.40

DEMAND_EMBB = 4650  # Total potential demand for eMBB
DEMAND_URLLC = 1600 # Total potential demand for URLLC

# --- 1. Define the MOOP Class (based on Algorithm 1) ---

class MOOP_PricingProblem(Problem):
    """
    This class defines the MOOP (Equation 32) for pymoo.
    It implements the objective functions (Fi, Fm) and constraints (C1-C11).
    
    Decision Variables (x):
    - x[0]: InP unit price for eMBB (vartheta_e)
    - x[1]: InP unit price for URLLC (vartheta_u)
    - x[2]: MVSO unit price for eMBB (p_e)
    - x[3]: MVSO unit price for URLLC (p_u)
    """
    
    def __init__(self, cap_geo, cap_meo, cap_leo, demand_embb, demand_urllc):
        self.cap_geo = cap_geo
        self.cap_meo = cap_meo
        self.cap_leo = cap_leo
        self.demand_embb = demand_embb
        self.demand_urllc = demand_urllc

        # --- A. Define Decision Variables ---
        # The paper simplifies this to 4 main prices.
        # x[0]: vartheta_e (InP price for eMBB)
        # x[1]: vartheta_u (InP price for URLLC)
        # x[2]: p_e (MVSO price for eMBB)
        # x[3]: p_u (MVSO price for URLLC)
        n_var = 4

        # --- B. Define Constraints (C1-C11) ---
        # We will implement all 11 constraints.
        # C1-C9 are handled by the admission control logic.
        # C10 and C11 are price-based.
        n_constr = 2 # C10 and C11

        super().__init__(n_var=n_var,
                         n_obj=2,
                         n_constr=n_constr,
                         xl=np.array([0.1, 0.1, 0.1, 0.1]),  # Lower bounds for prices
                         xu=np.array([20.0, 20.0, 30.0, 30.0])) # Upper bounds

    def _evaluate(self, x, out, *args, **kwargs):
        """
        This is the core "evaluate" function (Algorithm 1, lines 3-17).
        It calculates the objectives and constraints for a set of solutions.
        """
        
        # Arrays for objective values and constraints for each solution
        f1_vals = []
        f2_vals = []
        g1_vals = [] # For C10
        g2_vals = [] # For C11

        # Evaluate each solution (each row in x)
        for sol in x:
            inp_price_embb, inp_price_urllc, mvso_price_embb, mvso_price_urllc = sol

            # --- Simplified Revenue-Maximizing Allocation Logic ---
            # This logic is now internal to the optimizer. It assumes that
            # capacity will be filled to maximize revenue, without being tied
            # to a specific final allocation algorithm. This makes the
            # price optimization more general and fair for comparison.
            
            total_capacity = self.cap_geo + self.cap_meo + self.cap_leo
            alloc_embb = 0
            alloc_urllc = 0

            # Prioritize allocation based on which service is more profitable at the current MVSO prices.
            # This makes the optimization truly general, rather than biased to one algorithm.
            if mvso_price_embb >= mvso_price_urllc:
                # Prioritize eMBB if it's more profitable or equal
                alloc_embb = min(self.demand_embb, total_capacity)
                remaining_capacity = total_capacity - alloc_embb
                alloc_urllc = min(self.demand_urllc, remaining_capacity)
            else:
                # Prioritize URLLC if it's more profitable
                alloc_urllc = min(self.demand_urllc, total_capacity)
                remaining_capacity = total_capacity - alloc_urllc
                alloc_embb = min(self.demand_embb, remaining_capacity)

            # --- C. Calculate Objectives (Fi and Fm) ---
            
            # Objective 1: InP Revenue (Fi) (Equation 17)
            # MAXIMIZE: (alloc_embb * inp_price_embb) + (alloc_urllc * inp_price_urllc)
            # We return the *negative* for minimization.
            inp_revenue = (alloc_embb * inp_price_embb) + (alloc_urllc * inp_price_urllc)
            f1 = -inp_revenue
            
            # Objective 2: MVSO Revenue (Fm) (Equation 25)
            # MAXIMIZE: (alloc_embb * (mvso_price_embb - inp_price_embb)) + 
            #           (alloc_urllc * (mvso_price_urllc - inp_price_urllc))
            mvso_revenue = (alloc_embb * (mvso_price_embb - inp_price_embb)) + \
                           (alloc_urllc * (mvso_price_urllc - inp_price_urllc))
            f2 = -mvso_revenue

            f1_vals.append(f1)
            f2_vals.append(f2)

            # --- D. Calculate Constraints (C10, C11) ---
            # pymoo expects constraints in the form g(x) <= 0
            
            # C10: InP price must be less than MVSO price for each slice
            # g1: inp_price_embb - mvso_price_embb <= 0
            # g2: inp_price_urllc - mvso_price_urllc <= 0
            # We combine them: max(g1, g2) <= 0
            g_c10 = max(inp_price_embb - mvso_price_embb, inp_price_urllc - mvso_price_urllc)
            
            # C11: Revenue for MVSO must be positive
            # -(mvso_revenue) <= 0
            g_c11 = -mvso_revenue

            g1_vals.append(g_c10)
            g2_vals.append(g_c11)

        # --- E. Set Outputs ---
        out["F"] = np.column_stack([f1_vals, f2_vals])
        out["G"] = np.column_stack([g1_vals, g2_vals])

def get_nsga2_optimal_prices(cap_geo, cap_meo, cap_leo, demand_embb, demand_urllc):
    """
    Runs the NSGA-II optimization to find Pareto-optimal prices.
    """
    problem = MOOP_PricingProblem(
        cap_geo=cap_geo, cap_meo=cap_meo, cap_leo=cap_leo,
        demand_embb=demand_embb, demand_urllc=demand_urllc
    )
    algorithm = NSGA2(pop_size=100)
    res = minimize(problem,
                   algorithm,
                   ('n_gen', 200),
                   seed=1,
                   verbose=False) # Set to False for cleaner simulation output

    # Select the best solution from the Pareto front (max total revenue)
    optimal_revenues = res.F * -1
    total_revenues = np.sum(optimal_revenues, axis=1)
    best_idx = np.argmax(total_revenues)
    best_prices = res.X[best_idx]
    
    return best_prices

def get_heuristic_prices():
    """
    Returns a set of fixed, rule-based heuristic prices.
    - URLLC is priced higher than eMBB due to its criticality.
    - MVSO prices are higher than InP prices to ensure profit margin.
    """
    return np.array([
        5.0,  # InP eMBB Price
        10.0, # InP URLLC Price
        8.0,  # MVSO eMBB Price
        15.0  # MVSO URLLC Price
    ])


# --- 2. Run the NSGA-II Algorithm ---
if __name__ == "__main__":
    print("--- Starting NSGA-II Optimization (Standalone Test) ---")
    # Initialize our problem with the simulation parameters
    problem = MOOP_PricingProblem(
        cap_geo=CAP_GEO, cap_meo=CAP_MEO, cap_leo=CAP_LEO,
        demand_embb=DEMAND_EMBB, demand_urllc=DEMAND_URLLC
    )

    # Initialize the NSGA-II algorithm
    algorithm = NSGA2(pop_size=100)

    # Run the minimization
    res = minimize(problem,
                   algorithm,
                   ('n_gen', 200),
                   seed=1,
                   verbose=True)

    # --- 3. Interpret the Results ---

    print("\n--- Optimization Results: Pareto-Optimal Solutions ---")

    # res.X holds the decision variables (prices)
    # res.F holds the objective values (negative revenues)
    optimal_solutions = res.X
    optimal_revenues = res.F * -1 # Make revenues positive again

    print(f"\nFound {len(optimal_solutions)} optimal solutions on the Pareto front.\n")
    print("Columns: InP_eMBB_Price | InP_URLLC_Price | MVSO_eMBB_Price | MVSO_URLLC_Price | InP_Revenue | MVSO_Revenue")
    print("-" * 100)

    for prices, revenues in zip(optimal_solutions, optimal_revenues):
        print(f"  ${prices[0]:<15.2f} | ${prices[1]:<16.2f} | ${prices[2]:<16.2f} | ${prices[3]:<17.2f} | ${revenues[0]:<12.2f} | ${revenues[1]:<12.2f}")

    # Example of selecting a solution (e.g., the one with the highest total revenue)
    total_revenues = np.sum(optimal_revenues, axis=1)
    best_idx = np.argmax(total_revenues)
    best_prices = optimal_solutions[best_idx]
    best_revs = optimal_revenues[best_idx]

    print("\n--- Best Solution (based on max total revenue) ---")
    print(f"  InP Prices (eMBB/URLLC):      ${best_prices[0]:.2f} / ${best_prices[1]:.2f}")
    print(f"  MVSO Prices (eMBB/URLLC):     ${best_prices[2]:.2f} / ${best_prices[3]:.2f}")
    print(f"  InP Revenue:                  ${best_revs[0]:.2f}")
    print(f"  MVSO Revenue:                 ${best_revs[1]:.2f}")
    print(f"  Total System Revenue:         ${total_revenues[best_idx]:.2f}")

    print("\n--- Testing Heuristic Prices ---")
    heuristic_prices = get_heuristic_prices()
    print(f"  InP Prices (eMBB/URLLC):      ${heuristic_prices[0]:.2f} / ${heuristic_prices[1]:.2f}")
    print(f"  MVSO Prices (eMBB/URLLC):     ${heuristic_prices[2]:.2f} / ${heuristic_prices[3]:.2f}")