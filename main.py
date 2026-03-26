from src.data_loader import load_dataset
from src.preprocessing import preprocess_data
from src.models import train_linear_model, train_polynomial_model
from src.evaluation import evaluate_model
from src.visualization import plot_predictions, plot_residuals

def main():

    df = load_dataset()

    X_train, X_test, y_train, y_test = preprocess_data(df)

    lin_model = train_linear_model(X_train, y_train)
    poly_model, poly_transform = train_polynomial_model(X_train, y_train)

    lin_metrics, lin_pred = evaluate_model(lin_model, X_test, y_test)

    X_test_poly = poly_transform.transform(X_test)
    poly_metrics, poly_pred = evaluate_model(poly_model, X_test_poly, y_test)

    print("Linear Regression Metrics:", lin_metrics)
    print("Polynomial Regression Metrics:", poly_metrics)

    plot_predictions(y_test, lin_pred, "results/linear_predictions.png")
    plot_predictions(y_test, poly_pred, "results/polynomial_predictions.png")

    plot_residuals(y_test, lin_pred, "results/linear_residuals.png")
    plot_residuals(y_test, poly_pred, "results/polynomial_residuals.png")

if __name__ == "__main__":
    main()
