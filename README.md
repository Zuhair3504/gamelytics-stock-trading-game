# Gamelytics Stock Trading Game 

A reinforcement learning simulation from **Gamelytics** where a trading agent learns to beat the market.  
The agent is trained with a Deep Q-Network (DQN) to make sequential Buy, Sell, and Hold decisions over 30 trading days.

---

##  Overview
This project replicates a simplified stock-trading environment and uses **Reinforcement Learning (RL)** to optimize performance through simulated day trading sessions.

**Core features:**
- DQN-based trading agent (Stable-Baselines3)
- Custom Gym environment for market behavior
- Selenium-based automation to interact with the online Gamelytics simulation

---

## ⚙️ Methods
- **Environment:** Custom Gym Env with balance tracking and reward shaping  
- **Algorithm:** Deep Q-Learning (Stable-Baselines3 DQN)  
- **Evaluation:** Automated 30-day test cycles via browser simulation  

---

## Repository Structure
gamelytics-stock-trading-game/
├── scripts/
│ ├── rl_stock_trading_env.py # Training environment
│ ├── rl_stock_trading_agent.py # DQN automation + game interface
├── models/
│ └── tvm_rl_model.zip # Trained RL model (optional)
└── docs/
└── stock_trading_game_description.pdf


---

## Tech Stack
`Python`, `Stable-Baselines3`, `Gymnasium`, `Selenium`, `NumPy`, `Pandas`

---

## Author
**Zuhair Saeed**  
Finance & Business Analytics | Saint Louis University  
[github.com/Zuhair3504](https://github.com/Zuhair3504)
