import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path


def start_exercise_credit_card_fraud():
    # Load the data
    credit_card_fraud_csv = (Path(__file__).resolve().parent.parent.parent
                             / "resources" / "transaction_modified.csv")
    transactions = pd.read_csv(credit_card_fraud_csv)
    print(transactions.head())
    print(transactions.info())

    # How many fraudulent transactions?
    fraudulent_transactions = (transactions[transactions['isFraud'] == 1]
                               .filter(items=['isFraud']).count())
    print(f'How many fraudulent transactions? ${fraudulent_transactions}')

    # Summary statistics on amount column
    amounts = transactions[['amount']]
    print('summary statistics (amount): ', amounts.describe())

    prepare_data(transactions)

    # Create features and label variables
    features = transactions[['amount',
                             'isPayment',
                             'isMovement',
                             'accountDiff']]
    label = transactions['isFraud']

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(features, label,
                                                        test_size=0.3)

    scaler = normalize_data(X_train, X_test)

    model = create_model(X_train, X_test, y_train, y_test)
    predict_fraud(model, scaler)


def normalize_data(X_train, X_test):
    # Normalize the features variables
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return scaler


def create_model(X_train, X_test, y_train, y_test):
    # Fit the model to the training data
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Score the model on the training data
    training_score = model.score(X_train, y_train)
    print('Training score: ', training_score)

    # Score the model on the test data
    test_score = model.score(X_test, y_test)
    print('Test score: ', test_score)

    # Print the model coefficients
    intercept = model.intercept_
    coef = model.coef_
    print('Intercept: ', intercept)
    print('Coefs: ', coef)

    return model


def predict_fraud(model, scaler):
    # New transaction data
    transaction1 = np.array([123456.78, 0.0, 1.0, 54670.1])
    transaction2 = np.array([98765.43, 1.0, 0.0, 8524.75])
    transaction3 = np.array([543678.31, 1.0, 0.0, 510025.5])

    # Create a new transaction
    your_transaction = np.array([47154.24, 0.0, 1, 4643.02])

    # Combine new transactions into a single array
    sample_transactions = np.stack((transaction1,
                                    transaction2,
                                    transaction3,
                                    your_transaction))

    # Normalize the new transactions
    sample_transactions = scaler.transform(sample_transactions)

    # Predict fraud on the new transactions
    y_result = model.predict(sample_transactions)
    print('Predict fraud on the new transactions: ')
    print(y_result)
    # Show probabilities on the new transactions
    print('Show probabilities on the new transactions: ')
    print(np.array(model.predict_proba(sample_transactions))[:, 1])


def prepare_data(transactions):
    # Create isPayment field
    transactions['isPayment'] = [1 if t == 'PAYMENT' or t == 'DEBIT' else 0
                                 for t in transactions['type']]
    print(transactions.filter(items=['type', 'isPayment']))

    # Create isMovement field
    transactions['isMovement'] = [1 if t == 'CASH_OUT' or t == 'TRANSFER'
                                  else 0
                                  for t in transactions['type']]
    print(transactions.filter(items=['type', 'isMovement']))

    # Create accountDiff field
    accountDiff = (transactions['oldbalanceOrg']
                   - transactions['oldbalanceDest'])
    transactions['accountDiff'] = [abs(i) for i in accountDiff]
    print(transactions.filter(items=['oldbalanceOrg',
                                     'oldbalanceDest',
                                     'accountDiff']))
