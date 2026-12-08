# California-Housing-Price-Prediction
Analysis of the California Housing dataset using Python, Linear Regression, and K-Means clustering to predict median house values and evaluate whether clustering improves model performance.
# California Housing Price Prediction

## Project Overview

This project explores the California Housing dataset from Kaggle using data analysis and machine learning techniques. The main goal is to predict median house values and investigate whether K-Means clustering can improve the performance of a Linear Regression model.

The project compares three approaches:

1. Original Linear Regression model.
2. Linear Regression with cluster membership added as dummy variables.
3. Separate Linear Regression models trained within each of the six clusters.

## Dataset

The dataset contains housing information from different districts in California.

Some of the main variables include:

- `median_income`: Median income of the district.
- `housing_median_age`: Median age of houses.
- `total_rooms`: Total number of rooms.
- `total_bedrooms`: Total number of bedrooms.
- `population`: District population.
- `households`: Number of households.
- `latitude` and `longitude`: Geographic coordinates.
- `ocean_proximity`: Ocean proximity category.
- `median_house_value`: Target variable used for prediction.

The dataset was downloaded from Kaggle.

## Project Structure

```text
California-Housing/
│
├── clustering.py
├── eda.py
├── main.py
├── numer_clusters.py
├── regression_clusters.py
├── housing.csv
└── README.md
```

## 1. Data Cleaning

The initial data preparation included:

- Converting `ocean_proximity` into dummy variables using one-hot encoding.
- Replacing missing values in `total_bedrooms` with the column median.
- Removing duplicate observations.

## 2. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset and identify relationships between variables.

The analysis included:

- Examining correlations between numerical variables.
- Creating a correlation matrix.
- Visualizing relationships between housing characteristics and median house values.

## 3. Original Linear Regression

A Linear Regression model was developed to predict `median_house_value`.

The dataset was divided into:
- 80% training data.
- 20% testing data.

The model was evaluated using R², Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE).

**Results:**

| Metric | Result |
|---|---:|
| R² | 0.6254 |
| MAE | $50,670.74 |
| RMSE | $70,060.52 |

## 4. K-Means Clustering

K-Means was used to group properties based on their housing characteristics.

The clustering process included:

- Standardizing predictor variables using StandardScaler.
- Excluding `median_house_value` from the clustering inputs.
- Testing different numbers of clusters.
- Selecting six clusters based on the clustering evaluation.
- Using PCA to visualize the clusters in two dimensions.

The final model generated six clusters, each containing properties with similar characteristics.

## 5. Linear Regression + Clustering

The cluster assignments were converted into dummy variables and added to the original regression predictors.

This experiment tested whether information about cluster membership could improve house price predictions.

**Results:**

| Metric | Original Regression | Regression + Clusters |
|---|---:|---:|
| R² | 0.6254 | 0.6260 |
| MAE | $50,670.74 | $50,579.34 |
| RMSE | $70,060.52 | $70,006.95 |

The results showed a very small improvement across all three evaluation metrics.

## 6. Regression Within Each Cluster

For the final experiment, the dataset was divided into the six clusters, and a separate Linear Regression model was trained for each group.

Each model was evaluated independently using R², MAE, and RMSE.

This approach allowed the analysis of whether separate models could better predict house values for specific groups of properties.

However, smaller clusters had fewer observations available for training, which can affect model performance and reliability.

## 7. Conclusions

The results suggest that adding cluster membership to a Linear Regression model does not significantly improve its overall predictive performance.

This is expected because clustering and regression use information from the same original dataset. Clustering organizes existing observations but does not introduce new information.

Training separate regression models within each cluster may improve predictions for certain groups, but it also reduces the number of observations available to each model.

For future improvements, two approaches could be explored:

- **Neural Networks:** Use a more complex model to identify nonlinear relationships between housing characteristics and prices.
- **Feature Engineering:** Develop a deeper understanding of the dataset and create new variables that could provide additional information for predicting house values.

Overall, clustering was useful for identifying groups of similar properties and understanding the structure of the dataset, but it did not provide a meaningful improvement in the overall regression model.

## Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- K-Means Clustering
- Linear Regression
- Principal Component Analysis (PCA)

## How to Run

1. Clone or download this repository.
2. Make sure Python is installed.
3. Install the required libraries:

```bash
pip install pandas matplotlib seaborn scikit-learn
```

4. Make sure `housing.csv` is in the project directory.
5. Run the scripts:

```bash
python main.py
python eda.py
python numer_clusters.py
python clustering.py
python regression_clusters.py
```

