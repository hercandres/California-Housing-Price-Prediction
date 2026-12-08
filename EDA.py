# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 19:58:37 2026

@author: Personal
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import main

# Print correlations with median house value
# Select only numerical columns

df = main.clean()
numeric_df = df.select_dtypes(include=["number"])

# Calculate correlation matrix
correlation = numeric_df.corr()

# Correlations with median house value
print(correlation["median_house_value"].sort_values(ascending=False))

# Heatmap
plt.figure(figsize=(12, 8))

sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")

plt.title("California Housing Correlation Matrix")
plt.tight_layout()
plt.show()








