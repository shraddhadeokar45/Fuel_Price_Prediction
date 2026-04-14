import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("petrol.csv")

# Convert date column
df['date'] = pd.to_datetime(df['date'])
df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year

# Drop original date
df.drop('date', axis=1, inplace=True)

# Encode categorical columns
le_city = LabelEncoder()
le_state = LabelEncoder()

df['city'] = le_city.fit_transform(df['city'])
df['state'] = le_state.fit_transform(df['state'])

# Features and target
X = df[['city', 'state', 'day', 'month', 'year']]
y = df['rate']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model training
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))

# Save model and preprocessors
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(le_city, open("le_city.pkl", "wb"))
pickle.dump(le_state, open("le_state.pkl", "wb"))

print("Model and files saved successfully!")