import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

df = pd.read_csv("C:/Users/lenovo/OneDrive/Desktop/ML_project/hotel_bookings_cleaned.csv")

#Columns to drop
drop_columns = [
    "reservation_status",
    "reservation_status_date",
    "company",
    "agent",
    "name",
    "lead",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "email",
    "phone-number",
    "credit_card",
    "meal",
    "distribution_channel",
    "previous_bookings_not_canceled",
]
#Drop Columns if they exist
df = df.drop(
    columns = [col for col in drop_columns if col in df.columns]
)
target = "is_canceled"

X = df.drop(columns=[target])
y = df[target]

cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

categorical_transformer = Pipeline([
("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
("encoder", OrdinalEncoder(handle_unknown="use_encoded_value",
unknown_value=-1))
])

numerical_transformer = Pipeline([
("imputer", SimpleImputer(strategy="median"))
])

preprocessor = ColumnTransformer(
transformers=[
("cat", categorical_transformer, cat_cols),
("num", numerical_transformer, num_cols)
]
)

from sklearn.ensemble import RandomForestClassifier

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=50,        # down from 200
        max_depth=12,            # was unlimited — this is the big one
        min_samples_leaf=5,      # fewer, larger leaves
        min_samples_split=10,
        random_state=42,
        n_jobs=-1
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.2,
random_state=42
)
pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

joblib.dump(pipeline, "hotel_pipeline.pkl", compress=3)
joblib.dump(list(X.columns), "features.pkl")

import os
size_mb = os.path.getsize("hotel_pipeline.pkl") / (1024 * 1024)
print(f"Pipeline size: {size_mb:.1f} MB")

print("hotel_pipeline.pkl saved successfully")