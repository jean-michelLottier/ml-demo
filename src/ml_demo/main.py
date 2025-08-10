from ml_demo.linear_regression import main_linear_regression
from ml_demo.classification import main_classification
from ml_demo.logistic_regression import main_logistic_regression
from ml_demo.unsupervised import start_exercise_kmeans
from ml_demo.wrapper_methods import main_wrapper_methods


def main():
    while True:
        val = input(
            """
        1. Linear Regression
        2. Logistic Regression
        3. Classification
        4. Unsupervised Learning - K-Means Clustering
        5. Wrapper Methods
        exit. Quitter le programme

        Choisissez une catégorie parmi les options proposées : """
        )

        if val == "1":
            main_linear_regression()
        elif val == "2":
            main_logistic_regression()
        elif val == "3":
            main_classification()
        elif val == "4":
            start_exercise_kmeans()
        elif val == "5":
            main_wrapper_methods()
        else:
            exit()


if __name__ == "__main__":
    main()
