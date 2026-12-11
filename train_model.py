import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load Dataset
df = pd.read_csv("dataset/crime.csv")

# Remove Null Values
df = df.dropna()

# Label Encoding
le = LabelEncoder()
subgroup_le = LabelEncoder()

df['Area_Name'] = le.fit_transform(df['Area_Name'])

df['Group_Name'] = le.fit_transform(df['Group_Name'])

df['Sub_Group_Name'] = subgroup_le.fit_transform(df['Sub_Group_Name'])

# Features and Target
X = df[['Area_Name',
        'Year',
        'Group_Name',
        'Cases_Property_Recovered',
        'Cases_Property_Stolen',
        'Value_of_Property_Recovered']]

y = df['Sub_Group_Name']

# Train Test Split
xtrain, xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Random Forest Model
model = RandomForestClassifier()

model.fit(xtrain, ytrain)

# Prediction
prediction = model.predict(xtest)

# Accuracy
acc = accuracy_score(ytest, prediction)

print("Accuracy:", acc)

# Save Model
pickle.dump(model, open('model/model.pkl', 'wb'))

# Save Encoder
pickle.dump(subgroup_le, open('model/encoder.pkl', 'wb'))

print("Model Saved")