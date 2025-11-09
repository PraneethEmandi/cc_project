import numpy as np
from morl_agent import QLearningAgent
from morl_environment import NTN_Simulation_Environment
import matplotlib.pyplot as plt

# --- Constants ---
CAPACITY_CONFIG = {
    'geo': 5100 * 0.4,
    'meo': 5100 * 0.4,
    'leo': 5100 * 0.2
}
DATA_PATH = 'data/synthetic_traffic_data.csv'

def get_morl_prices():
    """
    This function encapsulates the entire MORL training process and returns
    the learned optimal price policy.
    """
    # --- 1. Setup ---
    # Create the environment
    env = NTN_Simulation_Environment(traffic_data_path=DATA_PATH, 
                                     capacity_config=CAPACITY_CONFIG)

    # --- 2. Hyperparameters ---
    MAX_EPISODES = 1000
    LEARNING_RATE = 0.1
    DISCOUNT_FACTOR = 0.95
    EPSILON_START = 1.0
    EPSILON_DECAY = 0.999
    EPSILON_MIN = 0.01

    # --- 3. Create Agents ---
    agent_InP = QLearningAgent(state_size=env.state_space_size, 
                               action_size=env.inp_action_space_size,
                               learning_rate=LEARNING_RATE,
                               discount_factor=DISCOUNT_FACTOR)

    agent_MVSO = QLearningAgent(state_size=env.state_space_size, 
                                action_size=env.mvso_action_space_size,
                                learning_rate=LEARNING_RATE,
                                discount_factor=DISCOUNT_FACTOR)

    # --- 4. Training Loop ---
    epsilon = EPSILON_START
    inp_rewards_history = []
    mvso_rewards_history = []

    for episode in range(MAX_EPISODES):
        state = env.reset()
        done = False
        total_inp_reward = 0
        total_mvso_reward = 0
        
        while not done:
            action_InP = agent_InP.choose_action(state, epsilon)
            action_MVSO = agent_MVSO.choose_action(state, epsilon)
            next_state, reward_InP, reward_MVSO, done = env.step(action_InP, action_MVSO)
            agent_InP.update_q_table(state, action_InP, reward_InP, next_state)
            agent_MVSO.update_q_table(state, action_MVSO, reward_MVSO, next_state)
            state = next_state
            total_inp_reward += reward_InP
            total_mvso_reward += reward_MVSO
        
        if epsilon > EPSILON_MIN:
            epsilon *= EPSILON_DECAY

        inp_rewards_history.append(total_inp_reward)
        mvso_rewards_history.append(total_mvso_reward)
        
        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1}/{MAX_EPISODES} | InP Reward: {total_inp_reward:.2f} | MVSO Reward: {total_mvso_reward:.2f}")

    # --- 5. Extract and Return Policy ---
    optimal_prices_by_hour = {}
    for hour in range(env.state_space_size):
        inp_action_idx = agent_InP.choose_action(hour, epsilon=0) 
        mvso_action_idx = agent_MVSO.choose_action(hour, epsilon=0)
        inp_price = env.inp_actions[inp_action_idx]
        mvso_price = env.mvso_actions[mvso_action_idx]
        optimal_prices_by_hour[hour] = np.array([inp_price, inp_price, mvso_price, mvso_price])
        
    # --- 6. Plot Training History ---
    plt.figure(figsize=(12, 6))
    plt.plot(inp_rewards_history, label='InP Agent Rewards')
    plt.plot(mvso_rewards_history, label='MVSO Agent Rewards')
    plt.title('Agent Rewards Over Training Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward per Episode')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/morl_training_rewards.png', dpi=300)
    print("\nPlot of training rewards saved to 'results/morl_training_rewards.png'")
    
    return optimal_prices_by_hour


if __name__ == "__main__":
    print("--- Starting MORL Training (Standalone Test) ---")
    morl_prices = get_morl_prices()
    print("\n--- Learned Optimal Prices (MORL) ---")
    for hour, prices in morl_prices.items():
        print(f"Hour {hour}: InP Price: ${prices[0]:.2f}, MVSO Price: ${prices[2]:.2f}")

