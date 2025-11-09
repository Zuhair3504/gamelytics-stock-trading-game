import os
import glob
import pandas as pd
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv
import gymnasium as gym

# Directory containing the data files
data_dir = '/Users/zuhairsaeed/Library/CloudStorage/OneDrive-Personal/SLU/Business Analytics/Stock Game/Data'

# Read and combine all CSV files
all_files = glob.glob(os.path.join(data_dir, "*.csv"))
data_list = []
for file in all_files:
    try:
        df = pd.read_csv(file)
        data_list.append(df)
    except Exception as e:
        print(f"Error reading {file}: {e}")
data = pd.concat(data_list, ignore_index=True)
print(f"Combined data contains {len(data)} rows.")

# Feature engineering for all data
data['Price_Change'] = data['stockprice'].diff().fillna(0)
data['Pct_Change'] = data['Price_Change'] / data['stockprice'].shift(1).fillna(0)

# Split data into training and testing
train_data = data.iloc[:int(len(data) * 0.8)]
test_data = data.iloc[int(len(data) * 0.8):]

# Custom Stock Trading Environment
class StockGameEnv(gym.Env):
    def __init__(self, data):
        super(StockGameEnv, self).__init__()
        self.data = data
        self.current_step = 0
        self.stock_owned = False
        self.buy_price = 0
        self.balance = 100
        self.holding_days = 0  # Track holding days

        # Define observation and action spaces
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=(6,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(3)  # 0: Hold, 1: Buy, 2: Sell

    def reset(self, *, seed=None, options=None):
        self.current_step = 0
        self.stock_owned = False
        self.buy_price = 0
        self.balance = 100
        self.holding_days = 0
        return self._get_obs(), {}

    def step(self, action):
        reward = 0
        done = False

        # Get current and next prices
        stock_price = self.data.iloc[self.current_step]['stockprice']
        next_price = self.data.iloc[self.current_step + 1]['stockprice'] if self.current_step + 1 < len(self.data) else stock_price
        pct_change = self.data.iloc[self.current_step]['Pct_Change']

        # Define rewards and actions
        if action == 1:  # Buy
            if not self.stock_owned and self.balance >= stock_price:
                self.stock_owned = True
                self.buy_price = stock_price
                self.balance -= stock_price
                reward = 10  # Positive reward for buying
                self.holding_days = 0
            else:
                reward = -10  # Penalize invalid buy
        elif action == 2:  # Sell
            if self.stock_owned:
                profit = stock_price - self.buy_price
                self.stock_owned = False
                self.buy_price = 0
                self.balance += stock_price
                reward = profit * 10 if profit > 0 else profit * 5  # Amplify rewards for high profits
                self.holding_days = 0
            else:
                reward = -10  # Penalize invalid sell
        elif action == 0:  # Hold
            self.holding_days += 1
            reward = -1 if self.holding_days > 2 else 2 * max(0, next_price - stock_price if self.stock_owned else stock_price - next_price)

        # Update step
        self.current_step += 1
        done = self.current_step >= len(self.data) - 1

        return self._get_obs(), reward, done, False, {}

    def _get_obs(self):
        stock_price = self.data.iloc[self.current_step]['stockprice']
        pct_change = self.data.iloc[self.current_step]['Pct_Change']
        profit_loss = self.balance + (stock_price if self.stock_owned else 0) - 100
        return np.array([
            stock_price / 100,        # Normalized stock price
            self.balance / 100,       # Normalized balance
            int(self.stock_owned),    # Stock owned (binary)
            pct_change,               # Percent change
            profit_loss / 100,        # Normalized profit/loss
            self.holding_days / 10    # Normalized holding days
        ])

# Prepare environment for training
env = DummyVecEnv([lambda: StockGameEnv(train_data)])

# Train RL agent
print("Starting training...")
model = DQN('MlpPolicy', env, verbose=1)
model.learn(total_timesteps=50000)
print("Training completed.")

# Save the model
model.save(f'{data_dir}/tvm_rl_model')
print("Updated RL model saved.")

# Test the model
print("Starting evaluation...")
test_env = StockGameEnv(test_data)
obs, _ = test_env.reset()

done = False
while not done:
    action, _ = model.predict(obs.reshape(1, -1))  # Reshape observation to match model input
    obs, reward, done, _, _ = test_env.step(action)  # Updated for compatibility with Gym API
    print(f"Action: {action}, Reward: {reward}, Balance: {test_env.balance}, Stock Owned: {test_env.stock_owned}")
