from .predict_credit_card_fraud import start_exercise_credit_card_fraud


def main_logistic_regression():
    invalid_choice = True
    while invalid_choice:
        val = input("""
        1. Logistic Regression - Predict Credit Card Fraud
        0. Retour au menu principal
        exit. Quitter le programme

        Choisissez une démo parmi les options proposées : """)

        if val == "1":
            start_exercise_credit_card_fraud()
            invalid_choice = False
        elif val == "0":
            print("\n")
            invalid_choice = False
        else:
            exit()
