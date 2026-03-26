from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

def train_linear_model(X_train, y_train):

    model = LinearRegression()
    model.fit(X_train, y_train)

    return model


def train_polynomial_model(X_train, y_train, degree=2):

    poly = PolynomialFeatures(degree=degree)

    X_poly = poly.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_poly, y_train)

    return model, poly
