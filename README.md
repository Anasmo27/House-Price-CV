🏠 Cairo House Price Prediction
📌 Overview

This project predicts house prices in Cairo based on key features such as:

Area (m²)

Number of Rooms

Number of Bathrooms

Location

The project uses machine learning regression models (KNN, Decision Tree, Random Forest) and evaluates them using cross-validation.

It also allows the user to input custom house details via the terminal and outputs the predicted price from each model with visualizations.

⚙️ Features

Preprocessing of categorical data (Location encoding).

Model training using K-Nearest Neighbors, Decision Tree, and Random Forest.

Cross-validation (5-Fold) for robust evaluation.

Performance metrics:

Mean Squared Error (MSE)

R² Score

User interaction through terminal input.

Visualization of model predictions.

🧑‍💻 Technologies Used

Python 3.x

Pandas – data manipulation

NumPy – numerical operations

Matplotlib – data visualization

Scikit-learn – machine learning models and evaluation

📂 Project Structure
House_Price_Project/
│── cairo_house_prices_expanded.csv   # Dataset
│── house_price_prediction.py         # Main script
│── README.md                         # Documentation

🚀 How to Run

Clone this repository or download the project.

git clone https://github.com/your-username/house-price-prediction.git
cd house-price-prediction


Install dependencies:

pip install -r requirements.txt


Run the script:

python house_price_prediction.py


Enter house details when prompted (example):

Area (m²): 120
Rooms: 3
Bathrooms: 2
Location (e.g., Zamalek, Nasr City, Heliopolis): Nasr City

📊 Example Output
Cross-Validation Results (5-Fold):
KNN: MSE=1200000.50, R²=0.72
Decision Tree: MSE=950000.30, R²=0.81
Random Forest: MSE=700000.20, R²=0.87

Predicted house price (in EGP):
KNN: 1,250,000 EGP
Decision Tree: 1,300,000 EGP
Random Forest: 1,280,000 EGP


A bar chart is also displayed comparing the predicted prices for the given input.

📈 Future Improvements

Expand dataset with more real Cairo housing data.

Add advanced models (XGBoost, Gradient Boosting).

Build a web interface using Flask/Django or Streamlit.

Integrate real-estate APIs for live data.