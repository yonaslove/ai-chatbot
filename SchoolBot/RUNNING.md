# How to Run SchoolBot

## Prerequisites
- Python 3.x installed.
- Required packages installed (Flask, NLTK, etc.).
  ```bash
  pip install flask nltk numpy scikit-learn requests textblob
  ```

## Running the Bot
1. Open your terminal.
2. Navigate to the project directory:
   ```bash
   cd "c:\Users\yoni\Downloads\Telegram Desktop\AIProject\AIProject\SchoolBot"
   ```
3. Run the bot script:
   ```bash
   python Bot.py
   ```
4. usage
   The bot will start a local web server. Open your browser and go to:
   http://127.0.0.1:5000

## Notes
- The bot automatically loads data from `dataset/Teachers.csv` and `dataset/Subjects.csv` on startup.
- If you add new data to these CSV files, you must restart the bot for the changes to take effect.
