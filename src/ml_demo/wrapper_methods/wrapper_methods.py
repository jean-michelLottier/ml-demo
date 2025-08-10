import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from mlxtend.plotting import plot_sequential_feature_selection as plot_sfs
import matplotlib.pyplot as plt


def start_exercise_wrapper_methods():
    data_r2 = Path(__file__).parent.parent.parent / "resources" / "data_r2.csv"
    health = pd.read_csv(data_r2, index_col=0)
    print(health.head())
    print("\n")

    # Split independent and dependent variables
    X = health.iloc[:, :-1]
    y = health.iloc[:, -1]

    # Logistic regression model
    lr = LogisticRegression(max_iter=1000)

    # Fit the model
    lr.fit(X, y)

    # Print the accuracy of the model
    print(f"Accuracy of the model: {lr.score(X, y)}")

    sequential_forward_selection(lr, X, y)
    sequential_backward_selection(lr, X, y)
    recursive_feature_elimination(lr, X, y)

    print("---------------------------------------\n")


def sequential_forward_selection(lr, X, y):
    print('Sequential Forward Selection (SFS) with Logistic Regression')
    sfs = SFS(lr,
              k_features=3,
              forward=True,
              floating=False,
              scoring='accuracy',
              cv=0)
    sfs.fit(X, y)
    # Print the chosen feature names
    print(f'Chosen feature names: {sfs.subsets_[3]['feature_names']}')

    # Print the accuracy of the model after sequential forward selection
    print(f'Accuracy after SFS: {sfs.subsets_[3]['avg_score']}')

    # Plot the model accuracy
    plot_sfs(sfs.get_metric_dict())
    plt.title('Sequential Forward Selection (SFS)')
    plt.show()


def sequential_backward_selection(lr, X, y):
    print('\nSequential Backward Selection (SBS) with Logistic Regression')
    sbs = SFS(lr,
              k_features=3,
              forward=False,
              floating=False,
              scoring='accuracy',
              cv=0)
    sbs.fit(X, y)
    # Print the chosen feature names
    print(f'Chosen feature names: {sbs.subsets_[3]['feature_names']}')

    # Print the accuracy of the model after sequential backward selection
    print(f'Accuracy after SBS: {sbs.subsets_[3]['avg_score']}')

    # Plot the model accuracy
    plot_sfs(sbs.get_metric_dict())
    plt.title('Sequential Backward Selection (SBS)')
    plt.show()


def recursive_feature_elimination(lr, X, y):
    print('\nRecursive Feature Elimination (RFE) with Logistic Regression')
    # Create a list of feature names
    feature_list = list(X.columns)

    X = np.array(X)
    y = np.array(y)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rfe = RFE(estimator=lr, n_features_to_select=3)
    rfe.fit(X_scaled, y)

    # Print the chosen feature names
    rfe_features = [f for (f, support) in zip(feature_list, rfe.support_)
                    if support]
    print(f'Chosen feature names: {rfe_features}')

    # Print the score of features
    print(f'Feature score: {rfe.score(X, y)}')
