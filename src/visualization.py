import matplotlib.pyplot as plt
import seaborn as sns

def plot_predictions(y_true, y_pred, path):

    plt.figure()
    sns.scatterplot(x=y_true, y=y_pred)
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title("Actual vs Predicted")
    plt.savefig(path)
    plt.close()


def plot_residuals(y_true, y_pred, path):

    residuals = y_true - y_pred

    plt.figure()
    sns.scatterplot(x=y_pred, y=residuals)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.savefig(path)
    plt.close()
