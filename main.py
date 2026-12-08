# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 20:23:02 2026

@author: Personal
"""

import pandas as pd

def clean():
    df = pd.read_csv("housing.csv")
    
    df = pd.get_dummies(df, columns=["ocean_proximity"], dtype=int)
    
    
    
    """Data CLeaning"""
    
    """Missing values"""
    
    #print(df.isnull().sum())
    
    #print((df.isnull().sum() / len(df)) * 100)
    
    #Replace the total_bedrooms with the median of the column (1%)
    
    df["total_bedrooms"] = df["total_bedrooms"].fillna(
        df["total_bedrooms"].median()
    )
    #Drop Duplicates
    df = df.drop_duplicates()
    
    return df



