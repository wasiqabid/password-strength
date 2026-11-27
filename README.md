# AI Password Strength Analyzer

A full-stack web application that connects a responsive HTML/CSS/JavaScript frontend to your trained Keras neural network (`password_model.h5`) and Scikit-Learn decision tree (`password_model.pkl`) models via a FastAPI backend.

## Included Files

- `app.py` — FastAPI server that loads both models, extracts the 5 password features (`length`, `uppercase`, `lowercase`, `digits`, `special`), and exposes `/predict`.
- `index.html` — Frontend web UI with live strength meter, feature counters, and probability breakdowns for both models.
- `password_model.h5` — Your trained Keras neural network model.
- `password_model.pkl` — Your trained Scikit-Learn `DecisionTreeClassifier` model.
- `requirements.txt` — Python dependencies.
- `run.bat` / `run.sh` — One-step startup scripts for Windows and macOS/Linux.

## Quick Start

1. Open a terminal inside this folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the server:
   ```bash
   uvicorn app:app --reload
   ```
4. Open your browser to **http://127.0.0.1:8000**.
