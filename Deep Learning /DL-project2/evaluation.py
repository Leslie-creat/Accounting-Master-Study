"""Evaluation metrics and plots"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)



def evaluate(y_true, score, cutoff=0.5):
    """
    Compute classification metrics for one model.

    Input : y_true - true labels (1 = positive, 0 = negative)
            score  - the model's score for each tweet (e.g. probability of positive)
            cutoff - tweets with score > cutoff are classified as positive
    Output: dictionary of metrics. Values are looked up by name, so they
            cannot be mixed up by unpacking them in the wrong order.
    """
    y_pred = np.where(score > cutoff, 1, 0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, score),
    }


def plot_loss(history, title="Training and validation loss"):
    """Plot training vs. validation loss per epoch from a Keras training history."""
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validation")
    plt.title(title)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend(loc="upper left")
    plt.show()


def diag_nn(model, history, x_test, y_test, plot=True):
    """
    Evaluate a trained Keras model on the test set.

    Predicts the test-set scores, computes the metrics with evaluate(),
    prints the main results and optionally plots training vs. validation loss.
    Returns the metrics as a dictionary.
    """
    yhat = model.predict(x_test, verbose=0).ravel()
    metrics = evaluate(y_test, yhat)

    print(f"AUC={metrics['auc']:.4f}  Accuracy={metrics['accuracy']:.4f}")
    print("Confusion matrix (rows: true 0/1, columns: predicted 0/1):")
    print(confusion_matrix(y_test, np.where(yhat > 0.5, 1, 0)))

    if plot:
        plot_loss(history)
    return metrics