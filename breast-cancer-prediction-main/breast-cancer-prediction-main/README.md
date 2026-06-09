# Breast Cancer Prediction ML Project

This project predicts whether a breast tumor is **malignant** or **benign** using Machine Learning.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Random Forest
- Git
- DVC

## Project Files
- `data.py` → Creates dataset CSV file  
- `src/train.py` → Trains the model  
- `src/evaluate.py` → Evaluates model accuracy  
- `dvc.yaml` → Pipeline file  

## How to Run

```bash
pip install -r requirements.txt
python data.py
python src/train.py
python src/evaluate.py
dvc repro