def start_exercise_knn():
    star_wars = [125, 1977, 11000000]
    raiders = [115, 1981, 18000000]
    mean_girls = [97, 2004, 17000000]

    print(f"Distance entre Star Wars et Raiders: {distance(star_wars, raiders)}")
    print(f"Distance entre Star Wars et Mean Girls: {distance(star_wars, mean_girls)}")
    print("\n")


def distance(movie1, movie2):
    somme_difference = 0
    for i in range(len(movie1)):
        somme_difference += (movie1[i] - movie2[i]) ** 2
    return somme_difference**0.5
