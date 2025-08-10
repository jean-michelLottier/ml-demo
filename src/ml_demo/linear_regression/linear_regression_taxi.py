import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def start_exercise_taxi():
    print("Start Exercise: Linear Regression - Taxi")

    training_df = setup()
    print(training_df.describe(include="all"))

    question_1(training_df)
    question_2(training_df)
    question_3(training_df)
    question_4(training_df)
    question_5(training_df)
    correlation_matrix(training_df)

    print("---------------------------------------\n")


def setup():
    print("Setup Exercise")
    chicago_taxi_dataset = pd.read_csv(
        "https://download.mlcc.google.com/mledu-datasets"
        "/chicago_taxi_train.csv"
    )
    # Updates dataframe to use specific columns.
    training_df = chicago_taxi_dataset[
        ["TRIP_MILES",
         "TRIP_SECONDS",
         "FARE",
         "COMPANY",
         "PAYMENT_TYPE",
         "TIP_RATE"]
    ]

    print("Read dataset completed successfully.")
    print("Total number of rows: {0}\n\n".format(len(training_df.index)))
    print(training_df.head(10))

    return training_df


def question_1(training_df: pd.Series):
    """Q1: What is the maximum fare?"""
    max_fare = training_df["FARE"].max()
    print("What is the maximum fare? \t\t\t\tAnswer: ${fare:.2f}"
          .format(fare=max_fare))


def question_2(training_df: pd.Series):
    """What is the mean distance across all trips?"""
    mean_distance = training_df["TRIP_MILES"].mean()
    print(
        "What is the mean distance across all trips? "
        "\t\tAnswer: {mean:.4f} miles"
        .format(mean=mean_distance)
    )


def question_3(training_df: pd.Series):
    """How many cab companies are in the dataset?"""
    num_unique_companies = training_df["COMPANY"].nunique()
    print(
        "How many cab companies are in the dataset? \t\tAnswer: {number}"
        .format(number=num_unique_companies)
    )


def question_4(training_df: pd.Series):
    """What is the most frequent payment type?"""
    most_freq_payment_type = (training_df["PAYMENT_TYPE"]
                              .value_counts()
                              .idxmax())
    print(
        "What is the most frequent payment type? \t\tAnswer: {type}".format(
            type=most_freq_payment_type
        )
    )


def question_5(training_df: pd.Series):
    """Are any features missing data?"""
    missing_values = training_df.isnull().sum().sum()
    print(
        "Are any features missing data? \t\t\t\tAnswer:",
        "No" if missing_values == 0 else "Yes",
    )


def correlation_matrix(training_df: pd.Series):
    print("\n")
    print("Generate a correlation matrix")
    print(training_df.corr(numeric_only=True))

    sns.pairplot(
        training_df,
        x_vars=["FARE", "TRIP_MILES", "TRIP_SECONDS"],
        y_vars=["FARE", "TRIP_MILES", "TRIP_SECONDS"],
    )
    plt.show()
