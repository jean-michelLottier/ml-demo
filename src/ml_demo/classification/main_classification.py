from .cancer_classifier import start_exercise_cancer_classifier
from .knn import start_exercise_knn
from .roc_curve_auc import start_exercise_roc_auc
from .fashion_mnist import start_exercise_fashion_mnist


def main_classification():
    invalid_choice = True
    while invalid_choice:
        val = input("""
        1. Classification - Cancer Classifier
        2. Classification - Courbe ROC et AUC
        3. Classification - KNN
        4. Classification - Fashion MNIST
        0. Retour au menu principal
        exit. Quitter le programme

        Choisissez une démo parmi les options proposées : """)

        print("\n")

        if val == "1":
            start_exercise_cancer_classifier()
            invalid_choice = False
        elif val == "2":
            start_exercise_roc_auc()
            invalid_choice = False
        elif val == "3":
            start_exercise_knn()
            invalid_choice = False
        elif val == "4":
            start_exercise_fashion_mnist()
            invalid_choice = False
        elif val == "0":
            print("\n")
            invalid_choice = False
        else:
            exit()
