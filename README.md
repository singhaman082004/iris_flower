# IrisIQ — Iris Flower Classifier

AI-powered full-stack application for classifying iris flowers into species from sepal and petal measurements.

## Quick start

### Backend

```powershell
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Place your dataset as `backend/iris.csv` (see [backend/DATASET.md](backend/DATASET.md)), then:

```powershell
python train.py
uvicorn main:app --reload
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

- Frontend: http://127.0.0.1:5173  
- API: http://127.0.0.1:8000  
- API docs: http://127.0.0.1:8000/docs  

## Project layout

```
Iris_classification/
├── backend/          # Training script, API, dataset, saved models
├── frontend/         # React + Vite web app
└── iris-flower-classification-analysis TASK 1 Machine Learning.ipynb
```

## Tech stack

**Backend:** Python · FastAPI · Uvicorn · scikit-learn · pandas · joblib  

**Frontend:** React · Vite · CSS3  

## Dataset

Add `backend/iris.csv` with columns: `sepal_length`, `sepal_width`, `petal_length`, `petal_width`, `species`.

After adding your file, run `python train.py` and start the API.
