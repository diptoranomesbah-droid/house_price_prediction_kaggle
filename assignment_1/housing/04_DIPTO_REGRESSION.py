import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, r2_score
# 1. load and clean
df = pd.read_csv("output.csv")
df = df.drop(columns=["date","street","city","statezip","country"])
df = df.fillna(df.median())          # fill empty cells
# 2. pick X and y
X = df.drop(columns=["price"])  # all other columns
y = df["price"]
# 3. split 80 / 20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=999)

# ==================================================
# 1. LINEAR REGRESSION
# ==================================================

# Default
model_linear_regression = LinearRegression()
model_linear_regression.fit(X_train, y_train)

y_pred = model_linear_regression.predict(X_test)

print("\nLinear Regression - Default")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))


# Experiment: fit_intercept = False
model_linear_regression_2 = LinearRegression(fit_intercept=False)
model_linear_regression_2.fit(X_train, y_train)

y_pred = model_linear_regression_2.predict(X_test)

print("\nLinear Regression - fit_intercept=False")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))


# ==================================================
# 2. DECISION TREE REGRESSOR
# ==================================================

# Default
model_decision_tree = DecisionTreeRegressor(random_state=999)
model_decision_tree.fit(X_train, y_train)

y_pred = model_decision_tree.predict(X_test)

print("\nDecision Tree - Default")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))


# Experiment: max_depth = 5
model_decision_tree_2 = DecisionTreeRegressor(max_depth=5, random_state=999)
model_decision_tree_2.fit(X_train, y_train)

y_pred = model_decision_tree_2.predict(X_test)

print("\nDecision Tree - max_depth=5")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))


# Experiment: min_samples_leaf = 5
model_decision_tree_3 = DecisionTreeRegressor(min_samples_leaf=5, random_state=999)
model_decision_tree_3.fit(X_train, y_train)

y_pred = model_decision_tree_3.predict(X_test)

print("\nDecision Tree - min_samples_leaf=5")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))


# ==================================================
# 3. RANDOM FOREST REGRESSOR
# ==================================================

# Default
model_random_forest = RandomForestRegressor(random_state=999)
model_random_forest.fit(X_train, y_train)

y_pred = model_random_forest.predict(X_test)

print("\nRandom Forest - Default")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))


# Experiment: n_estimators = 200
model_random_forest_2 = RandomForestRegressor(n_estimators=200, random_state=999)
model_random_forest_2.fit(X_train, y_train)

y_pred = model_random_forest_2.predict(X_test)

print("\nRandom Forest - n_estimators=200")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))


# Experiment: max_depth = 10
model_random_forest_3 = RandomForestRegressor(max_depth=10, random_state=999)
model_random_forest_3.fit(X_train, y_train)

y_pred = model_random_forest_3.predict(X_test)

print("\nRandom Forest - max_depth=10")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))


# ==================================================
# 4. K NEIGHBORS REGRESSOR
# ==================================================

# Default
model_k_neighbors = KNeighborsRegressor()
model_k_neighbors.fit(X_train, y_train)

y_pred = model_k_neighbors.predict(X_test)

print("\nK Neighbors Regressor - Default")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))


# Experiment: n_neighbors = 10
model_k_neighbors_2 = KNeighborsRegressor(n_neighbors=10)
model_k_neighbors_2.fit(X_train, y_train)

y_pred = model_k_neighbors_2.predict(X_test)

print("\nK Neighbors Regressor - n_neighbors=10")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))


# Experiment: weights = distance
model_k_neighbors_3 = KNeighborsRegressor(weights="distance")
model_k_neighbors_3.fit(X_train, y_train)

y_pred = model_k_neighbors_3.predict(X_test)

print("\nK Neighbors Regressor - weights=distance")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 :", round(r2_score(y_test, y_pred), 2))