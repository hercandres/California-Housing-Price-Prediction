# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 20:45:09 2026

@author: Personal
"""


import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from main import clean
from clustering import clustering


def regression():

    # Load cleaned data
    df = clean()

    X = df.drop(columns=["median_house_value"])
    X = X.drop(columns=["ocean_proximity_ISLAND"])

    y = df["median_house_value"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("Original Linear Regression")
    print("R2:", round(r2_score(y_test, predictions), 4))
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
    print("RMSE:", round(mean_squared_error(y_test, predictions) ** 0.5, 2))


def regression_clusters():

    # Load data with cluster assignments
    df = clustering()

    # Convert cluster into dummy variables
    df = pd.get_dummies(df, columns=["cluster"], dtype=int)

    # Separate predictors and target
    X = df.drop(columns=["median_house_value"])
    y = df["median_house_value"]

    # Remove one ocean proximity dummy
    X = X.drop(columns=["ocean_proximity_ISLAND"])

    # Remove one cluster dummy to avoid perfect multicollinearity
    X = X.drop(columns=["cluster_0"])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Evaluate
    print("\nLinear Regression + Clusters")
    print("R2:", round(r2_score(y_test, predictions), 4))
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
    print("RMSE:", round(mean_squared_error(y_test, predictions) ** 0.5, 2))


def regression_by_cluster():

    # Load data with cluster assignments
    df = clustering()

    # Evaluation results
    results = []

    # Loop through the six clusters
    for cluster in range(6):

        # Select properties belonging to this cluster
        cluster_df = df[df["cluster"] == cluster].copy()

        # Separate predictors and target
        X = cluster_df.drop(columns=["median_house_value", "cluster"])
        X = X.drop(columns=["ocean_proximity_ISLAND"])

        y = cluster_df["median_house_value"]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Predictions
        predictions = model.predict(X_test)

        # Calculate metrics
        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5

        # Store results
        results.append({
            "Cluster": cluster,
            "Properties": len(cluster_df),
            "R2": round(r2, 4),
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2)
        })

    # Display results
    results_df = pd.DataFrame(results)

    print("\nLinear Regression by Cluster")
    print(results_df.to_string(index=False))

    return results_df

if __name__ == "__main__":
    regression()
    regression_clusters()
    regression_by_cluster()