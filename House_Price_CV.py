# =========================
# Predict House Price from Features (Area, Rooms, Bathrooms, Location) + Cross Validation
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate, KFold
from sklearn.metrics import make_scorer, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# -------------------------
# 1) Load dataset
# -------------------------
file_path = r"C:\Users\ASUS\Desktop\python test\House_Price_CV\cairo_house_prices_expanded.csv"
data = pd.read_csv(file_path)

# Encode categorical column (Location)
le = LabelEncoder()
data["Location"] = le.fit_transform(data["Location"])

# Features (X) and Target (y)
X = data[["Area", "Rooms", "Bathrooms", "Location"]]
y = data["Price"]

# -------------------------
# 2) Models
# -------------------------
reg_models = {
    "KNN": KNeighborsRegressor(n_neighbors=5),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42, n_estimators=100)
}

# -------------------------
# 3) Cross Validation
# -------------------------
cv = KFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "MSE": make_scorer(mean_squared_error, greater_is_better=False),
    "R2": make_scorer(r2_score)
}

print("\nCross-Validation Results (5-Fold):")
cv_results = {}
for name, model in reg_models.items():
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=False)
    mean_mse = -scores["test_MSE"].mean()   # negate because sklearn returns negative for loss
    mean_r2 = scores["test_R2"].mean()
    cv_results[name] = (mean_mse, mean_r2)
    print(f"{name}: MSE={mean_mse:.2f}, R²={mean_r2:.2f}")

# -------------------------
# 4) Train models on full data for prediction
# -------------------------
for name, model in reg_models.items():
    model.fit(X, y)

# -------------------------
# 5) User Input
# -------------------------
print("\nEnter house details:")
user_area = float(input("Area (m²): "))
user_rooms = int(input("Rooms: "))
user_bathrooms = int(input("Bathrooms: "))
user_location = input("Location (e.g., Zamalek, Nasr City, Heliopolis): ")

# Convert location to encoded value
if user_location in le.classes_:
    user_location_encoded = le.transform([user_location])[0]
else:
    print("⚠️ Location not recognized, defaulting to 'Nasr City'")
    user_location_encoded = le.transform(["Nasr City"])[0]

user_input = np.array([[user_area, user_rooms, user_bathrooms, user_location_encoded]])

# -------------------------
# 6) Predictions for user input
# -------------------------
predictions = {}
print("\nPredicted house price (in EGP):")
for name, model in reg_models.items():
    pred_price = model.predict(user_input)[0]
    predictions[name] = pred_price
    print(f"{name}: {pred_price:,.0f} EGP")

# -------------------------
# 7) Visualization
# -------------------------
plt.figure(figsize=(6, 5))
plt.bar(predictions.keys(), predictions.values(), color=["orange", "blue", "green"])
plt.title(f"Predicted Price for Your Input\n(Area={user_area} m², Rooms={user_rooms}, "
          f"Baths={user_bathrooms}, Location={user_location})")
plt.ylabel("Price (EGP)")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.show()
