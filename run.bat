@echo off
cd /d "%~dp0"
echo === Rabindra Sangeet website ===
if not exist venv (
  echo Creating environment, this takes 1-2 minutes the first time...
  python -m venv venv
)
call venv\Scripts\activate
echo Installing packages...
pip install -q -r requirements.txt
if not exist model\rabindrasangeet_model.joblib (
  echo Training the category model...
  python train_model.py
)
if not exist model\tagore_detector.joblib (
  python train_detector.py
)
echo.
echo Open  http://127.0.0.1:5000  in your browser. Press Ctrl+C here to stop.
python app.py
pause
