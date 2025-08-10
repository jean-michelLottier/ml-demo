from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt


def start_exercise_roc_auc():
    print("-------- Exercice Classification - ROC Curve --------")
    '''
    Supposons que 'y_true' est le vecteur des classes réelles et
    'y_scores' les probabilités prédites pour la classe positive
    '''
    y_true = [0, 1, 1, 0, 1, 0, 0, 1]  # Classes réelles
    y_scores = [
        0.1,
        0.4,
        0.35,
        0.8,
        0.65,
        0.2,
        0.3,
        0.7,
    ]  # Probabilités prédites pour la classe positive

    # Calcul de la courbe ROC
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    # Tracé de la courbe ROC
    plt.figure()
    plt.plot(
        fpr,
        tpr,
        color="darkorange",
        lw=2,
        label="Courbe ROC (AUC = %0.2f)" % roc_auc
    )
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel("Taux de Faux Positifs (FPR)")
    plt.ylabel("Taux de Vrais Positifs (TPR)")
    plt.title("Courbe ROC")
    plt.legend(loc="lower right")
    plt.show()
