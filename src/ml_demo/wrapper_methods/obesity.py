# Import libraries
import pandas as pd
from sklearn.linear_model import LogisticRegression
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from mlxtend.plotting import plot_sequential_feature_selection as plot_sfs
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from pathlib import Path


def start_exercise_obesity():
    # Load the data
    obesity_csv = (Path(__file__).resolve().parent.parent.parent
                   / "resources" / "obesity.csv")
    obesity = pd.read_csv(obesity_csv)
    print(obesity.head())

    X = obesity.iloc[:, :-1]
    y = obesity.iloc[:, -1]

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X, y)

    accuracy_orig = lr.score(X, y)
    print(f"Accuracy original of the model: {accuracy_orig}")

    accuracy_sfs = sequential_forward_selection(lr, X, y)
    percent = accuracy_sfs / accuracy_orig
    print(f'Accuracy SFS is {percent:.4f}% of the original accuracy')

    accuracy_sbs = sequential_backward_selection(lr, X, y)
    percent = accuracy_sbs / accuracy_orig
    print(f'Accuracy SBS is {percent:.4f}% of the original accuracy')

    accuracy_rfe = recursive_feature_elimination(lr, X, y)
    percent = accuracy_rfe / accuracy_orig
    print(f'Accuracy RFE is {percent:.4f}% of the original accuracy')

    print("---------------------------------------\n")


def sequential_forward_selection(lr, X, y):
    print('Sequential Forward Selection (SFS) with Logistic Regression')
    k = 9
    sfs = SFS(lr, k_features=k, forward=True, floating=False,
              scoring='accuracy', cv=0)
    sfs.fit(X, y)
    print(f'\nResult of SFS with {k} features: {sfs.subsets_[k]}')
    print(f'Chosen feature names: {sfs.subsets_[k]["feature_names"]}')
    accuracy_sfs = sfs.subsets_[k]['avg_score']
    print(f'\nAccuracy of the model (SFS): {accuracy_sfs}')

    plot_sfs(sfs.get_metric_dict())
    plt.show()

    return accuracy_sfs


def sequential_backward_selection(lr, X, y):
    print('\nSequential Backward Selection (SBS) with Logistic Regression')
    k = 7
    sbs = SFS(lr, k_features=k, forward=False, floating=False,
              scoring='accuracy', cv=0)
    sbs.fit(X, y)
    print(f'\nResult of SBS with {k} features: {sbs.subsets_[k]}')
    print(f'Chosen feature names: {sbs.subsets_[k]["feature_names"]}')
    accuracy_sbs = sbs.subsets_[k]['avg_score']
    print(f'\nAccuracy of the model (SBS): {accuracy_sbs}')

    plot_sfs(sbs.get_metric_dict())
    plt.show()

    return accuracy_sbs


def recursive_feature_elimination(lr, X, y):
    print('\nRecursive Feature Elimination (RFE) with Logistic Regression')
    features = X.columns
    X_scaled = StandardScaler().fit_transform(X)
    rfe = RFE(lr, n_features_to_select=8)
    rfe.fit(X_scaled, y)
    rfe_features = [f for (f, support) in zip(features, rfe.support_)
                    if support]
    print(f'Chosen feature names: {rfe_features}')
    accuracy_rfe = rfe.score(X_scaled, y)
    print(f'\nAccuracy of the model (RFE): {accuracy_rfe}')

    return accuracy_rfe
