from .honey_production import start_exercise_honey_production
from .linear_regression_taxi import start_exercise_taxi
from .tennis_ace import start_exercise_tennis_ace


def main_linear_regression():
    invalid_choice = True
    while invalid_choice:
        val = input("""
        1. Linear Regreesion - Honey Production
        2. Linear Regression - Lancer l'exercise Taxi
        3. Linear Regression - Tennis Ace
        0. Retour au menu principal
        exit. Quitter le programme

        Choisissez une démo parmi les options proposées : """)

        if val == "1":
            start_exercise_honey_production()
            invalid_choice = False
        elif val == "2":
            start_exercise_taxi()
            invalid_choice = False
        elif val == "3":
            start_exercise_tennis_ace()
            invalid_choice = False
        elif val == "0":
            print("\n")
            invalid_choice = False
        else:
            exit()
