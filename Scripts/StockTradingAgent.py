import os
import subprocess
import numpy as np
from stable_baselines3 import DQN
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.service import Service
import time

# Constants
MODEL_PATH = 'Conncect the model (Stock Trading Env) to this instance here'
DOWNLOAD_DIR = 'Your download file path'
CHROMEDRIVER_PATH = 'Your Chromedriver'
GAME_URL = 'https://www.gamelytics.net/stock-trading-game.html'
EMAIL = 'Your Email'
PASSWORD = 'Your Password'

# Set up the Chrome WebDriver
def setup_driver():
    chrome_options = webdriver.ChromeOptions()
    chrome_options.add_experimental_option("prefs", {
        "download.default_directory": DOWNLOAD_DIR,
        "download.prompt_for_download": False,
        "profile.default_content_setting_values.automatic_downloads": 1
    })
    service = Service(CHROMEDRIVER_PATH)
    return webdriver.Chrome(service=service, options=chrome_options)

# Functions for login, game state, and actions
def login_to_game(driver, email, password):
    driver.get(GAME_URL)
    time.sleep(2)  # Allow page to load

    email_input = WebDriverWait(driver, 10).until(
        EC.presence_of_element_located((By.NAME, "login-email"))
    )
    password_input = driver.find_element(By.NAME, "login-password")
    email_input.send_keys(email)
    password_input.send_keys(password)

    login_button = WebDriverWait(driver, 10).until(
        EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[data-formid="membership-login-form"]'))
    )
    login_button.click()
    time.sleep(5)  # Wait for login to process

def fetch_game_state(driver):
    """Fetches the current game state from the web app."""
    try:
        stock_price = float(driver.find_element(By.ID, "stockprice").get_attribute("value").strip("$"))
        balance = float(driver.find_element(By.ID, "balance").get_attribute("value").strip("$"))
        score = float(driver.find_element(By.ID, "score").get_attribute("value").strip("$"))
        return stock_price, balance, score
    except Exception as e:
        print(f"Error fetching game state: {e}")
        return None, None, None

def perform_action(driver, action, stock_owned):
    """Executes the predicted action in the game."""
    try:
        if action == 1 and not stock_owned:  # Buy
            buy_button = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.XPATH, '/html/body/div[1]/div[2]/div/div/div/div/div/div/div[5]/div/input[4]'))
            )
            buy_button.click()
            return True  # Stock is now owned
        elif action == 2 and stock_owned:  # Sell
            sell_button = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.XPATH, '/html/body/div[1]/div[2]/div/div/div/div/div/div/div[5]/div/input[5]'))
            )
            sell_button.click()
            return False  # Stock is no longer owned
        print("Skipping invalid action.")
    except Exception as e:
        print(f"Error performing action: {e}")
    return stock_owned  # No change in stock ownership

def move_to_next_day(driver):
    """Advances the game to the next day."""
    try:
        next_day_button = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.XPATH, '/html/body/div[1]/div[2]/div/div/div/div/div/div/div[5]/div/input[6]'))
        )
        next_day_button.click()
        time.sleep(0.5)  # Allow time for UI updates
    except Exception as e:
        print(f"Error moving to next day: {e}")

def download_csv(driver):
    """Downloads the CSV file from the game."""
    try:
        download_button = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.XPATH, '/html/body/div[1]/div[2]/div/div/div/div/div/div/div[5]/div/button'))
        )
        download_button.click()
        time.sleep(2)  # Allow time for the download
        print("CSV downloaded successfully.")
    except Exception as e:
        print(f"Error downloading CSV: {e}")

# Game logic
def play_game(driver, rl_model, days=30):
    stock_owned = False
    prev_action = -1  # Track previous action to enforce rules

    for day in range(days):
        stock_price, balance, score = fetch_game_state(driver)
        if stock_price is None:
            break
        print(f"Day {day + 1}: Stock Price: {stock_price}, Balance: {balance}, Score: {score}, Stock Owned: {stock_owned}")

        # Prepare observation for the RL model
        obs = np.array([
            stock_price / 100,
            balance / 100,
            int(stock_owned),
            0,  # Placeholder for Pct_Change (requires additional data)
            0   # Placeholder for profit/loss (requires additional data)
        ]).reshape(1, -1)

        # Predict action
        action, _ = rl_model.predict(obs)
        print(f"Action predicted by the model: {action}")

        # Enforce rules on actions
        if action == prev_action:
            action = 0  # Hold if the same action is repeated
        if action == 2 and not stock_owned:
            action = 0  # Cannot sell without owning stock
        elif action == 1 and stock_owned:
            action = 0  # Cannot buy when stock is already owned

        # Perform action and update state
        stock_owned = perform_action(driver, action, stock_owned)
        prev_action = action
        move_to_next_day(driver)

    print("30-day game cycle completed. Downloading data...")
    download_csv(driver)

# Main execution loop
driver = setup_driver()
try:
    rl_model = DQN.load(MODEL_PATH)  # Reload the updated RL model
    login_to_game(driver, EMAIL, PASSWORD)
    play_game(driver, rl_model, days=30)
except Exception as e:
    print(f"An error occurred: {e}")
finally:
    driver.quit()
