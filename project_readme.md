# IIT Project - Forest Products Demand Spike Detection

## Setup Instructions:

1. Install Python 3.x and Visual Studio Code (VS Code).
2. Open VS Code and open the project folder containing these files.
3. Open a terminal (Terminal → New Terminal).
4. Create a virtual environment and activate: python -m venv .venv
.venv\Scripts\activate.bat # Windows PowerShell
5. Upgrade pip and install dependencies: pip install --upgrade pip
pip install -r requirements.txt
6. Run data preprocessing: python data_pipeline.py
7. Train models: python model_training.py
8. Launch dashboard:python -m streamlit run app.py
9. Interact with the dashboard in your browser at http://localhost:8501.

## Notes:
- Ensure your dataset `iit_dataset.xlsx` is in the project folder.
- Modify code files as needed for enhancements.
python data_pipeline.py
python model_training.py
python -m streamlit run app.py
