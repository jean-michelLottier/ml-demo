import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from pathlib import Path


def start_exercise_tennis_ace():

    # load and investigate the data here:
    tennis_stat_csv = (Path(__file__).resolve().parent.parent.parent
                       / "resources" / "tennis_stats.csv")
    tennisStat = pd.read_csv(tennis_stat_csv)
    print(tennisStat)

    # perform exploratory analysis here:
    features = tennisStat[['BreakPointsOpportunities']]
    outcome = tennisStat[['Winnings']]

    plot_features_outcome(features, outcome)

    # perform single feature linear regressions here:
    perform_single_feature_linear_regressions(features, outcome)

    # perform two feature linear regressions here:
    perform_two_feature_linear_regressions(tennisStat)

    # perform multiple feature linear regressions here:
    perform_multiple_feature_linear_regressions(tennisStat)

    print("---------------------------------------\n")


def plot_features_outcome(features, outcome):
    plt.scatter(features, outcome)
    plt.show()
    plt.clf()


def perform_single_feature_linear_regressions(features, outcome):
    X_train, X_test, Y_train, Y_test = train_test_split(features, outcome,
                                                        train_size=0.8)

    model = LinearRegression()
    model.fit(X_train, Y_train)
    model.score(X_test, Y_test)

    y_predicted = model.predict(X_test)

    plt.scatter(Y_test, y_predicted, alpha=0.4)
    plt.show()
    plt.clf()


def perform_two_feature_linear_regressions(tennisStat):
    features_1 = tennisStat[['FirstServeReturnPointsWon']]
    outcome = tennisStat[['Winnings']]

    X1_train, X1_test, Y1_train, Y1_test = train_test_split(features_1,
                                                            outcome,
                                                            train_size=0.8)

    model = LinearRegression()
    model.fit(X1_train, Y1_train)
    model.score(X1_test, Y1_test)
    Y1_predicted = model.predict(X1_test)

    plt.scatter(Y1_test, Y1_predicted, alpha=0.4)
    plt.show()
    plt.clf()


def perform_multiple_feature_linear_regressions(tennisStat):
    model = sm.OLS.from_formula(
        'Winnings ~ FirstServe + BreakPointsOpportunities',
        data=tennisStat).fit()
    # print(model.params)

    plt.plot(tennisStat['BreakPointsOpportunities'],
             model.params[0] + model.params[1]*tennisStat['FirstServe']
             + model.params[2]*tennisStat['BreakPointsOpportunities'],
             color='blue')
    plt.plot(tennisStat['FirstServe'],
             model.params[0] + model.params[1]*tennisStat['FirstServe']
             + model.params[2]*tennisStat['BreakPointsOpportunities'],
             color='red')
    plt.show()
