import numpy as np

class QLearningAgent:
    """
    Implements a simple Q-learning agent.
    """
    def __init__(self, state_size, action_size, learning_rate=0.1, discount_factor=0.95):
        self.state_size = state_size
        self.action_size = action_size
        self.lr = learning_rate
        self.gamma = discount_factor
        
        # Initialize the Q-table with zeros
        self.q_table = np.zeros((state_size, action_size))

    def choose_action(self, state, epsilon):
        """
        Chooses an action using an epsilon-greedy policy.
        With probability epsilon, it explores (chooses a random action).
        With probability 1-epsilon, it exploits (chooses the best known action).
        """
        if np.random.rand() < epsilon:
            # Explore: choose a random action
            return np.random.choice(self.action_size)
        else:
            # Exploit: choose the best action for the current state
            return np.argmax(self.q_table[state, :])

    def update_q_table(self, state, action, reward, next_state):
        """
        Updates the Q-table using the Bellman equation.
        (Algorithm 2, line 11)
        """
        # Get the best Q-value for the next state
        max_next_q = np.max(self.q_table[next_state, :])
        
        # Get the current Q-value
        current_q = self.q_table[state, action]
        
        # Calculate the new Q-value using the Q-learning formula
        new_q = current_q + self.lr * (reward + self.gamma * max_next_q - current_q)
        
        # Update the table
        self.q_table[state, action] = new_q
