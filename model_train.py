import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import OneHotEncoder

from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

import joblib



# Dummy dataset (replace later with your real data if needed)

# data = {

#     "primary_task": ["Coding", "Reading", "Writing", "Coding", "Studying"],

#     "distraction_source": ["YouTube", "Social Media", "Email", "Games", "Notifications"],

#     "time_of_day": ["Morning", "Afternoon", "Evening", "Night", "Morning"],

#     "location": ["Home", "Library", "Office", "Home", "Cafe"],

#     "distraction_frequency_per_hour": [5, 8, 3, 10, 2],

#     "focus_loss_duration_minutes": [10, 20, 5, 30, 3],

#     "uses_focus_tool": ["Yes", "No", "Yes", "No", "Yes"],

#     "self_reported_focus_level": [1, 0, 1, 0, 1]

# }



df = pd.read_csv(r"D:\BME L4 T1\bme400\fastapi_learning\code\awesome-project\distraction_dataset\digital_distraction_source_dataset.csv")



X = df.drop("self_reported_focus_level", axis=1)

y = df["self_reported_focus_level"]



categorical_columns = [

    'primary_task',

    'distraction_source',

    'time_of_day',

    'location',

    'uses_focus_tool'

]



numerical_columns = [

    'distraction_frequency_per_hour',

    'focus_loss_duration_minutes'

]



preprocessor = ColumnTransformer(

    transformers=[

        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_columns),

        ('num', 'passthrough', numerical_columns)

    ]

)



pipeline = Pipeline([

    ('preprocessing', preprocessor),

    ('model', RandomForestClassifier(random_state=42))

])



pipeline.fit(X, y)



joblib.dump(pipeline, "focus_pipeline.pkl")



print("✅ Model trained and saved!")