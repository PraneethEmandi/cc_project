import numpy as np
import pandas as pd
from admissionControl import rev_max_allocation

class NTN_Simulation_Environment:
    """
    Implements the simulation environment for the MORL agents (Algorithm 2).
    """
    
    def __init__(self, traffic_data_path, capacity_config):
        self.traffic_data = pd.read_csv(traffic_data_path)
        self.capacity_config = capacity_config
        
        self.total_hours = len(self.traffic_data)
        self.current_total_hour = 0
        
        self.state_space_size = 24 
        
        self.inp_actions = np.linspace(0.6, 9.0, 15)
        self.mvso_actions = np.linspace(0.67, 10.0, 15)
        
        self.inp_action_space_size = len(self.inp_actions)
        self.mvso_action_space_size = len(self.mvso_actions)

    def _get_state(self):
        return self.current_total_hour % 24

    def reset(self):
        self.current_total_hour = 0
        return self._get_state()

    def step(self, action_inp_index, action_mvso_index):
        inp_price = self.inp_actions[action_inp_index]
        mvso_price = self.mvso_actions[action_mvso_index]
        
        # For this simplified environment, we apply the single chosen price to both services
        inp_price_embb, inp_price_urllc = inp_price, inp_price
        mvso_price_embb, mvso_price_urllc = mvso_price, mvso_price

        if inp_price >= mvso_price:
            reward_InP = -1000
            reward_MVSO = -1000
        else:
            current_demand = self.traffic_data.iloc[self.current_total_hour]
            actual_embb_demand = current_demand['embb_demand']
            actual_urllc_demand = current_demand['urllc_demand']

            ac_result = rev_max_allocation(
                total_capacity_geo=self.capacity_config['geo'],
                total_capacity_meo=self.capacity_config['meo'],
                total_capacity_leo=self.capacity_config['leo'],
                embb_demand=actual_embb_demand,
                urllc_demand=actual_urllc_demand
            )
            
            alloc_embb = ac_result['embb_alloc']
            alloc_urllc = ac_result['urllc_alloc']

            reward_InP = (alloc_embb * inp_price_embb) + (alloc_urllc * inp_price_urllc)
            
            reward_MVSO = (alloc_embb * (mvso_price_embb - inp_price_embb)) + \
                          (alloc_urllc * (mvso_price_urllc - inp_price_urllc))

        self.current_total_hour += 1
        
        next_state = self._get_state()
        done = (self.current_total_hour >= self.total_hours)
        
        return next_state, reward_InP, reward_MVSO, done
