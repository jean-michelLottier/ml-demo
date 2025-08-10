from .wrapper_methods import start_exercise_wrapper_methods
from .obesity import start_exercise_obesity


def main_wrapper_methods():
    invalid_choice = True
    while invalid_choice:
        val = input("""
        1. Wrapper Methods - SFS, SBS, RFE
        2. Wrapper Methods - Obesity
        0. Retour au menu principal
        exit. Quitter le programme

        Choisissez une démo parmi les options proposées : """)

        if val == "1":
            start_exercise_wrapper_methods()
            invalid_choice = False
        elif val == "2":
            start_exercise_obesity()
            invalid_choice = False
        elif val == "0":
            print("\n")
            invalid_choice = False
        else:
            exit()
