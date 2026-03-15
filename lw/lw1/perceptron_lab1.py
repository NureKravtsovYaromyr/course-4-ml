import numpy as np
import matplotlib.pyplot as plt

N = 100  

X = np.random.randn(N, 2)

true_w = np.array([2, -1])
true_b = 0.5

y = np.sign(X @ true_w + true_b)
y[y == 0] = 1

indices = np.random.permutation(N)
train_size = int(0.8 * N)

train_idx = indices[:train_size]
test_idx = indices[train_size:]

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

class Perceptron:
    def __init__(self, lr=0.1, epochs=100):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.random.randn(n_features)
        self.b = 0

        for epoch in range(self.epochs):
            errors = 0
            for i in range(n_samples):
                linear_output = np.dot(X[i], self.w) + self.b
                prediction = np.sign(linear_output)

                if prediction == 0:
                    prediction = 1

                if prediction != y[i]:
                    self.w += self.lr * y[i] * X[i]
                    self.b += self.lr * y[i]
                    errors += 1

            if errors == 0:
                print(f"Навчання завершено за {epoch+1} епох")
                break

    def predict(self, X):
        linear_output = np.dot(X, self.w) + self.b
        predictions = np.sign(linear_output)
        predictions[predictions == 0] = 1
        return predictions

model = Perceptron(lr=0.1, epochs=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = np.mean(y_pred == y_test)

print("Accuracy:", accuracy)
print("Ваги:", model.w)
print("Зміщення:", model.b)

plt.figure(figsize=(8, 6))

plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', alpha=0.7)

x1_vals = np.linspace(-3, 3, 100)
x2_vals = -(model.w[0] * x1_vals + model.b) / model.w[1]

plt.plot(x1_vals, x2_vals, 'k-', linewidth=2)

plt.title("Одношаровий перцептрон")
plt.xlabel("x1")
plt.ylabel("x2")
plt.grid()
plt.show()