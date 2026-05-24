# Dataset instructions

Place your CSV file here with this exact name:

**`iris.csv`**

## Required columns

| Column         | Description                    |
|----------------|--------------------------------|
| `sepal_length` | Sepal length in cm (number)    |
| `sepal_width`  | Sepal width in cm (number)     |
| `petal_length` | Petal length in cm (number)    |
| `petal_width`  | Petal width in cm (number)     |
| `species`      | Species label (text)           |

## Accepted species labels

Examples that work out of the box:

- `setosa`, `versicolor`, `virginica`
- `Iris-setosa`, `Iris-versicolor`, `Iris-virginica`

After adding the file, run:

```powershell
python train.py
uvicorn main:app --reload
```

Then start the frontend with `npm run dev` in the `frontend` folder.
