from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt


def start_exercise_cancer_classifier():
    print("-------- Exercice Classification - Cancer Classifier --------")
    # Step 1
    breast_cancer_data = load_breast_cancer()

    # Step 2
    print(breast_cancer_data.feature_names)
    print(breast_cancer_data.data[0])
    print('\n')

    # Step 3
    print(breast_cancer_data.target_names)
    print(breast_cancer_data.target)
    print('\n')

    # Step 4 import train_test_split function

    # Step 5 & 6
    (training_data,
     validation_data,
     training_labels,
     validation_labels) = train_test_split(breast_cancer_data.data,
                                           breast_cancer_data.target,
                                           test_size=0.2,
                                           random_state=100)

    # Step 7
    print(f'Number of training samples: {len(training_data)}')
    # print(f'Number of validation samples: {len(training_labels)}')
    print('\n')

    accuracies = []

    # Step 12 - k = 23
    for k in range(1, 101):
        # Step 8 & 9
        classifier = KNeighborsClassifier(n_neighbors=k)
        # Step 10
        classifier.fit(training_data, training_labels)
        # Step 11 - score = 0.947
        # print(f'k={k} - score={classifier.score(validation_data, validation_labels)}')
        accuracies.append(classifier.score(validation_data, validation_labels))

    # Step 14
    k_list = range(1, 101)

    # Step 16 & 17
    plt.plot(k_list, accuracies)
    plt.xlabel('k')
    plt.ylabel('Validation Accuracy')
    plt.title('Breast Cancer Classifier Accuracy')
    plt.show()

    print("---------------------------------------\n")
