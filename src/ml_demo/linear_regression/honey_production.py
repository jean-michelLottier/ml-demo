import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn import linear_model
from pathlib import Path


def start_exercise_honey_production():
    honey_production_csv = (Path(__file__).resolve().parent.parent.parent
                            / "resources" / "honey_production.csv")
    df = pd.read_csv(honey_production_csv)
    print("Honey Production Data samples:")
    print(df.head())

    prod_per_year = df.groupby(by='year').totalprod.mean().reset_index()
    print("\nProduction per year:")
    print(prod_per_year)

    X = prod_per_year.year
    X = X.values.reshape(-1, 1)
    y = prod_per_year.totalprod
    plt.scatter(X, y)

    regr = linear_model.LinearRegression()
    regr.fit(X, y)
    print("\nLinear Regression Coefficients:")
    print(regr.coef_[0])
    print("Intercept:")
    print(regr.intercept_)

    y_predict = regr.predict(X)
    plt.plot(X, y_predict)

    X_future = np.array(range(2013, 2051))
    X_future = X_future.reshape(-1, 1)
    future_predict = regr.predict(X_future)
    plt.plot(X_future, future_predict)

    plt.show()
    print("---------------------------------------\n")
