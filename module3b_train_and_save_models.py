import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

datasets = {
    "Typical": "typical.csv",
    "Athletic": "athletic.csv",
    "Diver": "diver.csv"
}

for user_type, file_name in datasets.items():
    data = pd.read_csv(file_name)

    X = data.drop(["target", "user_type"], axis=1)
    y = data["target"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    model_file = f"model_{user_type.lower()}.pkl"
    joblib.dump(model, model_file)

    print(f"✔ {user_type} model saved as {model_file}")
