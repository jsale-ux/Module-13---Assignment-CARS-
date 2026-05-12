# Cars Assignment
# Name: Jastine Mae Sale

# Install first if needed:
# pip install pandas matplotlib scipy scikit-learn openpyxl

import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import f_oneway
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

# Question 1: Import data
cars = pd.read_csv("CARS.csv")   # change file name if needed
print("Question 1: Data imported successfully")
print(cars.head())
print(cars.shape)


# Question 2: Count cars by Origin
print("\nQuestion 2: Count of cars by Origin")
origin_counts = cars.groupby("Origin").size()
print(origin_counts)


# Question 3: Bar chart with values
plt.figure(figsize=(8, 5))
bars = plt.bar(origin_counts.index, origin_counts.values)

plt.title("Number of Cars by Origin")
plt.xlabel("Origin")
plt.ylabel("Number of Cars")

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        str(int(bar.get_height())),
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()


# Question 4: Missing values in each column
print("\nQuestion 4: Missing values by column")
missing_values = cars.isnull().sum()
print(missing_values)


# Question 5: ANOVA - MPG_City by cylinders 4, 6, and 8
print("\nQuestion 5: ANOVA Test for MPG_City by Cylinders")

cars_anova = cars[cars["Cylinders"].isin([4, 6, 8])]

mpg_4 = cars_anova[cars_anova["Cylinders"] == 4]["MPG_City"].dropna()
mpg_6 = cars_anova[cars_anova["Cylinders"] == 6]["MPG_City"].dropna()
mpg_8 = cars_anova[cars_anova["Cylinders"] == 8]["MPG_City"].dropna()

f_stat, p_value = f_oneway(mpg_4, mpg_6, mpg_8)

print("F-statistic:", f_stat)
print("P-value:", p_value)

print("\nAverage MPG_City by Cylinders:")
print(cars_anova.groupby("Cylinders")["MPG_City"].mean())


# Question 6: Regression - Predict MPG_City using Horsepower and Weight
print("\nQuestion 6: Multiple Linear Regression")

regression_data = cars[["Horsepower", "Weight", "MPG_City"]].dropna()

X = regression_data[["Horsepower", "Weight"]]
y = regression_data["MPG_City"]

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))

print("R-squared:", r2)
print("Intercept:", model.intercept_)
print("Horsepower coefficient:", model.coef_[0])
print("Weight coefficient:", model.coef_[1])
print("Mean Absolute Error:", mae)
print("Root Mean Squared Error:", rmse)