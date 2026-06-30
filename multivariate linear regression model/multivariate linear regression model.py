import numpy as np
import pandas as pd

# Create a realistic synthetic dataset for a linear regression problem.
# Example: predicting house price based on multiple features.
np.random.seed(42)

n_samples = 100000

# Features:
# 1. lot_size (thousands of square feet)
# 2. num_bedrooms
# 3. num_bathrooms
# 4. house_age (years)
# 5. distance_to_city_center (miles)
lot_size = np.random.normal(loc=12, scale=3, size=n_samples)
num_bedrooms = np.random.randint(2, 6, size=n_samples)
num_bathrooms = np.random.randint(1, 4, size=n_samples)
house_age = np.random.randint(0, 50, size=n_samples)
distance_to_city_center = np.random.uniform(1, 20, size=n_samples)

# True coefficients for the synthetic linear model
true_coeffs = {
    'intercept': 50_000,
    'lot_size': 8_000,
    'num_bedrooms': 15_000,
    'num_bathrooms': 10_000,
    'house_age': -1_200,
    'distance_to_city_center': -2_500,
}

# Generate the target variable with noise.
noise = np.random.normal(loc=0, scale=10_000, size=n_samples)
price = (
    true_coeffs['intercept']
    + true_coeffs['lot_size'] * lot_size
    + true_coeffs['num_bedrooms'] * num_bedrooms
    + true_coeffs['num_bathrooms'] * num_bathrooms
    + true_coeffs['house_age'] * house_age
    + true_coeffs['distance_to_city_center'] * distance_to_city_center
    + noise
)

# Put data into a pandas DataFrame for easy inspection.
df = pd.DataFrame({
    'lot_size': lot_size,
    'num_bedrooms': num_bedrooms,
    'num_bathrooms': num_bathrooms,
    'house_age': house_age,
    'distance_to_city_center': distance_to_city_center,
    'price': price,
})

# Simple from-scratch linear regression using normal equations.
X = np.column_stack([
    np.ones(n_samples),
    df[['lot_size', 'num_bedrooms', 'num_bathrooms', 'house_age', 'distance_to_city_center']].values,
])
y = df['price'].values.reshape(-1, 1)

theta = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)

coefficients = {
    'intercept': float(theta[0]),
    'lot_size': float(theta[1]),
    'num_bedrooms': float(theta[2]),
    'num_bathrooms': float(theta[3]),
    'house_age': float(theta[4]),
    'distance_to_city_center': float(theta[5]),
}


#print(df.describe())
#print(df['price'].tolist())



def calc_cost(x, y, w, b):
    """Calculate the cost function for linear regression
    inp:
    X: numpy array of shape (m, n) containing the input features
    y: numpy array of shape (m,) containing the target values
    w: numpy array of shape (n,) containing the weights
    b: scalar bias term

    out: scalar cost value
    """

    m = x.shape[0]
    y_pred = np.dot(x, w) + b
    cost = 1 / (2*m) * np.sum((y_pred - y) ** 2)
    return cost

def calc_diff(x, y, w, b):
    """Calculate the gradient of the cost function for linear regression.

    inp:
    X: numpy array of shape (m, n) containing the input features
    y: numpy array of shape (m,) containing the target values
    w: numpy array of shape (n,) containing the weights
    b: scalar bias term

    out:
    dj_dw: numpy array of shape (n,) containing the gradient with respect to weights
    dj_db: scalar gradient with respect to bias
    """

    m = x.shape[0]
    error = np.dot(x, w) + b - y
    dj_dw = (1 / m) * (x.T @ error)
    dj_db = (1 / m) * np.sum(error)
    return dj_dw, dj_db


def gradient_descent(x, y, w_in, b_in, alpha, num_iters):
    """Perform gradient descent to learn w and b
    inp:
    X: numpy array of shape (m, n) containing the input features
    y: numpy array of shape (m,) containing the target values
    w_in: numpy array of shape (n,) containing the initial weights
    b_in: scalar initial bias term
    alpha: learning rate
    num_iters: number of iterations to run gradient descent

    out:
    w: learned weights after gradient descent
    b: learned bias after gradient descent
    j_history: list of cost values at each iteration
    """

    j_history = []
    w = w_in.copy()
    b = b_in

    for i in range(num_iters):
        j_history.append(float(calc_cost(x, y, w, b)))
        if i % 100 == 0:
            print(f'Iteration {i}: Cost {j_history[i]}')
        dj_dw, dj_db = calc_diff(x, y, w, b)
        temp_w = w - alpha * dj_dw
        temp_b = b - alpha * dj_db
        w = temp_w
        b = temp_b

    return w, b, j_history


def display(x, y, w, b, j_history):
    """Display the learned weights and bias
    inp:
    X: numpy array of shape (m, n) containing the input features
    y: numpy array of shape (m,) containing the target values
    w: numpy array of shape (n,) containing the learned weights
    b: scalar learned bias term
    j_history: list of cost values at each iteration
    """

    print(f'Learned weights: {w}')
    print(f'Learned bias: {b}')
    for i in range(len(j_history)):
        if i % 100 == 0:
            print(f'Iteration {i}: Cost {j_history[i]}')


def graph(j_history):
    """Graph the cost function over iterations
    inp:
    j_history: list of cost values at each iteration
    """

    import matplotlib.pyplot as plt

    plt.plot(j_history)
    plt.xlabel('Iterations')
    plt.ylabel('Cost')
    plt.title('Cost Function over Iterations')
    plt.show()



if __name__ == '__main__':
    print('Sample dataset:')
    print(df.head())
    print('\nLearned coefficients (normal equation):')
    for name, value in coefficients.items():
        print(f'{name}: {value:.2f}')

    # Use normal equation solution for predictions (full-scale features)
    X_features = df[['lot_size', 'num_bedrooms', 'num_bathrooms', 'house_age', 'distance_to_city_center']].values
    y_vec = df['price'].values

    # Produce a short cost history by running gradient descent starting at the normal-equation solution
    # This keeps the optimization near the optimum and avoids divergence.
    w_init = np.array([0, 0, 0, 0, 0])
    b_init = 0
    alpha = 4e-5
    num_iters = 100000
    w_learned, b_learned, j_history = gradient_descent(X_features, y_vec, w_init, b_init, alpha, num_iters)

    print('\nResults after short gradient descent run:')
    print('Learned weights:', w_learned)
    print('Learned bias:', b_learned)
    print(f"true coefficients: {true_coeffs}")

    try:
        graph(j_history)
    except ModuleNotFoundError:
        print('\nmatplotlib is not installed; to see graphs run:')
        print('pip install matplotlib')
