# GBR values from the dataset you provided
DEFAULT_EMBB_SLICE_GBR = 115  # ω2, 115 Mbps
DEFAULT_URLLC_SLICE_GBR = 47   # ω1, 47 Mbps

def rev_max_allocation(total_capacity_geo, total_capacity_meo, total_capacity_leo,
                       embb_demand, urllc_demand,
                       embb_slice_gbr=DEFAULT_EMBB_SLICE_GBR,
                       urllc_slice_gbr=DEFAULT_URLLC_SLICE_GBR):
    """
    Implements the paper's proposed Rev-Max algorithm (Algorithm 4, lines 4-8).
    It prioritizes eMBB (high revenue) first, then allocates URLLC.
    """
    
    # --- 1. Initialize remaining capacities ---
    remaining_geo = total_capacity_geo
    remaining_meo = total_capacity_meo
    remaining_leo = total_capacity_leo
    
    allocated_embb = 0
    allocated_urllc = 0
    
    unmet_embb = embb_demand
    unmet_urllc = urllc_demand

    urllc_on_meo = 0
    urllc_on_geo = 0

    # --- 2. Allocate eMBB (Priority 1) ---
    # Keep allocating eMBB slices as long as there is demand and capacity
    # Order: GEO -> MEO -> LEO
    
    # Track how much demand is left to fill in this loop
    embb_demand_to_fill = embb_demand 
    
    while embb_demand_to_fill >= embb_slice_gbr:
        if remaining_geo >= embb_slice_gbr:
            remaining_geo -= embb_slice_gbr
            allocated_embb += embb_slice_gbr
            embb_demand_to_fill -= embb_slice_gbr
        elif remaining_meo >= embb_slice_gbr:
            remaining_meo -= embb_slice_gbr
            allocated_embb += embb_slice_gbr
            embb_demand_to_fill -= embb_slice_gbr
        elif remaining_leo >= embb_slice_gbr:
            remaining_leo -= embb_slice_gbr
            allocated_embb += embb_slice_gbr
            embb_demand_to_fill -= embb_slice_gbr
        else:
            # Not enough capacity in any layer for another eMBB slice
            break
            
    # Calculate final unmet eMBB demand
    unmet_embb = embb_demand_to_fill

    # --- 3. Allocate URLLC (Priority 2) ---
    # Allocate remaining capacity to URLLC
    # Order: LEO -> MEO -> GEO (offloading to MEO/GEO incurs penalties)
    
    # Track how much demand is left to fill
    urllc_demand_to_fill = urllc_demand
    
    while urllc_demand_to_fill >= urllc_slice_gbr:
        if remaining_leo >= urllc_slice_gbr:
            remaining_leo -= urllc_slice_gbr
            allocated_urllc += urllc_slice_gbr
            urllc_demand_to_fill -= urllc_slice_gbr
        elif remaining_meo >= urllc_slice_gbr:
            remaining_meo -= urllc_slice_gbr
            allocated_urllc += urllc_slice_gbr
            urllc_demand_to_fill -= urllc_slice_gbr
            urllc_on_meo += urllc_slice_gbr # Penalty
        elif remaining_geo >= urllc_slice_gbr:
            remaining_geo -= urllc_slice_gbr
            allocated_urllc += urllc_slice_gbr
            urllc_demand_to_fill -= urllc_slice_gbr
            urllc_on_geo += urllc_slice_gbr # Penalty
        else:
            # Not enough capacity in any layer for another URLLC slice
            break
            
    # Calculate final unmet URLLC demand
    unmet_urllc = urllc_demand_to_fill

    # --- 4. Return results (as in Algorithm 4, line 8) ---
    total_unallocated = remaining_geo + remaining_meo + remaining_leo
    total_unmet_demand = unmet_embb + unmet_urllc
    
    print(f"[Rev-Max] Allocated eMBB: {allocated_embb} | Allocated URLLC: {allocated_urllc} | Unmet: {total_unmet_demand} | Unallocated: {total_unallocated}")
    
    return {
        "urllc_alloc": allocated_urllc,
        "embb_alloc": allocated_embb,
        "unallocated_capacity": total_unallocated,
        "unmet_demand": total_unmet_demand,
        "urllc_on_meo": urllc_on_meo,
        "urllc_on_geo": urllc_on_geo
    }

    # --- 3. Allocate URLLC (Priority 2) ---
    # Allocate remaining capacity (LEO ONLY) to URLLC
    
    # Track how much demand is left to fill
    urllc_demand_to_fill = urllc_demand
    
    while urllc_demand_to_fill >= urllc_slice_gbr:
        if remaining_leo >= urllc_slice_gbr:
            # Only LEO is checked for URLLC to meet SLA
            remaining_leo -= urllc_slice_gbr
            allocated_urllc += urllc_slice_gbr
            urllc_demand_to_fill -= urllc_slice_gbr
        else:
            # No more LEO capacity for this URLLC slice
            break
            
    # Calculate final unmet URLLC demand
    unmet_urllc = urllc_demand_to_fill

    # --- 4. Return results (as in Algorithm 4, line 8) ---
    total_unallocated = remaining_geo + remaining_meo + remaining_leo
    total_unmet_demand = unmet_embb + unmet_urllc
    
    print(f"[Rev-Max] Allocated eMBB: {allocated_embb} | Allocated URLLC: {allocated_urllc} | Unmet: {total_unmet_demand} | Unallocated: {total_unallocated}")
    
    return {
        "urllc_alloc": allocated_urllc,
        "embb_alloc": allocated_embb,
        "unallocated_capacity": total_unallocated,
        "unmet_demand": total_unmet_demand
    }


def max_min_fairness_allocation(total_capacity_geo, total_capacity_meo, total_capacity_leo,
                                embb_demand, urllc_demand,
                                embb_slice_gbr=DEFAULT_EMBB_SLICE_GBR,
                                urllc_slice_gbr=DEFAULT_URLLC_SLICE_GBR):
    """
    Implements the Max-Min benchmark (Algorithm 4, lines 11-13).
    It prioritizes the minimum demand (URLLC) first.
    It wrongly checks LEO -> MEO -> GEO for URLLC, which causes SLA violations.
    """
    
    # --- 1. Initialize remaining capacities ---
    remaining_geo = total_capacity_geo
    remaining_meo = total_capacity_meo
    remaining_leo = total_capacity_leo
    
    allocated_embb = 0
    allocated_urllc = 0
    
    unmet_embb = embb_demand
    unmet_urllc = urllc_demand
    
    urllc_on_meo = 0
    urllc_on_geo = 0
    
    # --- 2. Allocate URLLC (Priority 1) ---
    # Order: LEO -> MEO -> GEO (This is the flaw that causes penalties)
    urllc_demand_to_fill = urllc_demand
    
    while urllc_demand_to_fill >= urllc_slice_gbr:
        if remaining_leo >= urllc_slice_gbr:
            remaining_leo -= urllc_slice_gbr
            allocated_urllc += urllc_slice_gbr
            urllc_demand_to_fill -= urllc_slice_gbr
        elif remaining_meo >= urllc_slice_gbr:
            # Allocating to MEO (violates SLA!)
            remaining_meo -= urllc_slice_gbr
            allocated_urllc += urllc_slice_gbr
            urllc_on_meo += urllc_slice_gbr
            urllc_demand_to_fill -= urllc_slice_gbr
        elif remaining_geo >= urllc_slice_gbr:
            # Allocating to GEO (violates SLA!)
            remaining_geo -= urllc_slice_gbr
            allocated_urllc += urllc_slice_gbr
            urllc_on_geo += urllc_slice_gbr
            urllc_demand_to_fill -= urllc_slice_gbr
        else:
            break
            
    unmet_urllc = urllc_demand_to_fill

    # --- 3. Allocate eMBB (Priority 2) ---
    # Allocate remaining capacity to eMBB
    embb_demand_to_fill = embb_demand
    
    while embb_demand_to_fill >= embb_slice_gbr:
        if remaining_geo >= embb_slice_gbr:
            remaining_geo -= embb_slice_gbr
            allocated_embb += embb_slice_gbr
            embb_demand_to_fill -= embb_slice_gbr
        elif remaining_meo >= embb_slice_gbr:
            remaining_meo -= embb_slice_gbr
            allocated_embb += embb_slice_gbr
            embb_demand_to_fill -= embb_slice_gbr
        elif remaining_leo >= embb_slice_gbr:
            remaining_leo -= embb_slice_gbr
            allocated_embb += embb_slice_gbr
            embb_demand_to_fill -= embb_slice_gbr
        else:
            break
            
    unmet_embb = embb_demand_to_fill

    # --- 4. Return results ---
    total_unallocated = remaining_geo + remaining_meo + remaining_leo
    total_unmet_demand = unmet_embb + unmet_urllc
    
    print(f"[Max-Min] Allocated eMBB: {allocated_embb} | Allocated URLLC: {allocated_urllc} | Unmet: {total_unmet_demand} | Unallocated: {total_unallocated}")
    
    return {
        "urllc_alloc": allocated_urllc,
        "embb_alloc": allocated_embb,
        "unallocated_capacity": total_unallocated,
        "unmet_demand": total_unmet_demand,
        "urllc_on_meo": urllc_on_meo,
        "urllc_on_geo": urllc_on_geo
    }

def round_robin_allocation(total_capacity_geo, total_capacity_meo, total_capacity_leo,
                           embb_demand, urllc_demand,
                           embb_slice_gbr=DEFAULT_EMBB_SLICE_GBR,
                           urllc_slice_gbr=DEFAULT_URLLC_SLICE_GBR):
    """
    Implements the Round Robin benchmark (Algorithm 4, lines 14-16).
    It alternates allocating one slice of eMBB and one slice of URLLC.
    """
    remaining_geo = total_capacity_geo
    remaining_meo = total_capacity_meo
    remaining_leo = total_capacity_leo
    
    allocated_embb = 0
    allocated_urllc = 0
    
    embb_demand_to_fill = embb_demand
    urllc_demand_to_fill = urllc_demand

    # Loop while there is still demand for at least one slice type
    while embb_demand_to_fill >= embb_slice_gbr or urllc_demand_to_fill >= urllc_slice_gbr:
        allocation_made_in_cycle = False

        # 1. Try to allocate one eMBB slice
        if embb_demand_to_fill >= embb_slice_gbr:
            if remaining_geo >= embb_slice_gbr:
                remaining_geo -= embb_slice_gbr
                allocated_embb += embb_slice_gbr
                embb_demand_to_fill -= embb_slice_gbr
                allocation_made_in_cycle = True
            elif remaining_meo >= embb_slice_gbr:
                remaining_meo -= embb_slice_gbr
                allocated_embb += embb_slice_gbr
                embb_demand_to_fill -= embb_slice_gbr
                allocation_made_in_cycle = True
            elif remaining_leo >= embb_slice_gbr:
                remaining_leo -= embb_slice_gbr
                allocated_embb += embb_slice_gbr
                embb_demand_to_fill -= embb_slice_gbr
                allocation_made_in_cycle = True

        # 2. Try to allocate one URLLC slice
        if urllc_demand_to_fill >= urllc_slice_gbr:
            if remaining_leo >= urllc_slice_gbr: # URLLC only on LEO
                remaining_leo -= urllc_slice_gbr
                allocated_urllc += urllc_slice_gbr
                urllc_demand_to_fill -= urllc_slice_gbr
                allocation_made_in_cycle = True
        
        # If no allocation was possible in a full cycle, break to prevent infinite loop
        if not allocation_made_in_cycle:
             break

    total_unallocated = remaining_geo + remaining_meo + remaining_leo
    total_unmet_demand = embb_demand_to_fill + urllc_demand_to_fill
    
    print(f"[RoundRobin] Allocated eMBB: {allocated_embb} | Allocated URLLC: {allocated_urllc} | Unmet: {total_unmet_demand} | Unallocated: {total_unallocated}")
    
    return {
        "urllc_alloc": allocated_urllc,
        "embb_alloc": allocated_embb,
        "unallocated_capacity": total_unallocated,
        "unmet_demand": total_unmet_demand,
        "urllc_on_meo": 0, # Round robin for URLLC respects SLA
        "urllc_on_geo": 0,
    }

# --- EXAMPLE ---
# Using the parameters from Table II (17:00hr)
total_capacity = 5100
cap_leo = total_capacity * 0.20  # Assuming 20% LEO from paper
cap_meo = total_capacity * 0.40  # Assuming 40% MEO
cap_geo = total_capacity * 0.40  # Assuming 40% GEO

demand_eMBB = 4650
demand_URLLC = 1600

print("--- Running Rev-Max (Proposed) ---")
rev_max_allocation(cap_geo, cap_meo, cap_leo, demand_eMBB, demand_URLLC)

print("\n--- Running Max-Min (Benchmark) ---")
max_min_fairness_allocation(cap_geo, cap_meo, cap_leo, demand_eMBB, demand_URLLC)

print("\n--- Running Round Robin (Benchmark) ---")
round_robin_allocation(cap_geo, cap_meo, cap_leo, demand_eMBB, demand_URLLC)