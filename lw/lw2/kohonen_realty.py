import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import random

# Генерація вибірки

random.seed(42)
np.random.seed(42)

# Класи нерухомості

CLASS_NAMES = [
    "Квартира-студія",
    "Однокімнатна квартира",
    "Двокімнатна квартира",
    "Приватний будинок",
    "Елітна нерухомість"
]

NUM_FEATURES = 10
NUM_CLASSES = 5
NUM_SAMPLES_PER_CLASS = 15  # прикладів на клас

# Середні ознаки класів
class_means = np.array([
    # площа кімн пов рік відст балк ціна рем санвуз парк
    [28,     1,    5,    0.6,  3.0,   0.3,  35,   3,    1,      0.1],  # студія
    [45,     1,    4,    0.7,  4.0,   0.7,  28,   3,    1,      0.3],  # 1-кімн
    [65,     2,    3,    0.75, 5.0,   0.8,  25,   3,    1,      0.4],  # 2-кімн
    [120,    4,    1,    0.8,  8.0,   1.0,  20,   4,    2,      1.0],  # будинок
    [180,    5,    10,   0.9,  1.5,   1.0,  80,   5,    3,      1.0],  # еліт
], dtype=float)

class_stds = np.array([
    [5,   0.1,  2, 0.05, 0.5,  0.2, 5,  0.5, 0.1, 0.2],
    [8,   0.1,  2, 0.05, 1.0,  0.2, 4,  0.5, 0.1, 0.2],
    [12,  0.2,  2, 0.05, 1.5,  0.2, 4,  0.5, 0.1, 0.2],
    [25,  0.5,  0.5, 0.05, 2.0, 0.1, 3,  0.5, 0.3, 0.1],
    [40,  0.5,  3, 0.05, 0.5,  0.1, 15, 0.3, 0.5, 0.1],
], dtype=float)

def generate_dataset(n_per_class=NUM_SAMPLES_PER_CLASS):
    """Генерує навчальну вибірку"""
    X, y = [], []
    for cls in range(NUM_CLASSES):
        samples = np.random.normal(
            class_means[cls], class_stds[cls],
            size=(n_per_class, NUM_FEATURES)
        )
        samples = np.clip(samples, 0, None)  # без від'ємних
        X.append(samples)
        y.extend([cls] * n_per_class)
    return np.vstack(X), np.array(y)

def normalize(X):
    """Нормалізація вхідних векторів до [0, 1]"""
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    denom = X_max - X_min
    denom[denom == 0] = 1
    return (X - X_min) / denom, X_min, X_max

# Карта Кохонена

class KohonenSOM:
    def __init__(self, map_rows=5, map_cols=5, n_features=NUM_FEATURES,
                 n_epochs=200, lr_init=0.5, neighborhood='rectangular'):
        self.map_rows = map_rows
        self.map_cols = map_cols
        self.n_features = n_features
        self.n_epochs = n_epochs
        self.lr_init = lr_init
        self.neighborhood = neighborhood  # 'rectangular' або 'gaussian'

        # Початкові ваги
        self.weights = np.random.rand(map_rows, map_cols, n_features) * 0.1
        self.errors = []  # помилки навчання

    def _distance(self, x, i, j):
        """Евклідова відстань від вхідного вектора до нейрону (i,j)"""
        return np.sqrt(np.sum((x - self.weights[i, j]) ** 2))

    def _find_bmu(self, x):
        """Знайти нейрон-переможець (Best Matching Unit)"""
        min_dist = np.inf
        bmu = (0, 0)
        for i in range(self.map_rows):
            for j in range(self.map_cols):
                d = self._distance(x, i, j)
                if d < min_dist:
                    min_dist = d
                    bmu = (i, j)
        return bmu

    def _neighborhood_func(self, bmu, i, j, radius):
        """Функція сусідства"""
        dist2 = (i - bmu[0]) ** 2 + (j - bmu[1]) ** 2
        if self.neighborhood == 'rectangular':
            # Прямокутне
            if abs(i - bmu[0]) <= radius and abs(j - bmu[1]) <= radius:
                return 1.0
            return 0.0
        else:
            # Гаусове
            return np.exp(-dist2 / (2 * radius ** 2))

    def fit(self, X):
        """Навчання карти Кохонена"""
        n = len(X)
        initial_radius = max(self.map_rows, self.map_cols) / 2
        time_constant = self.n_epochs / np.log(initial_radius + 1e-8)

        self.errors = []

        for epoch in range(self.n_epochs):
            # Спадання lr і радіуса
            lr = self.lr_init * np.exp(-epoch / self.n_epochs)
            radius = initial_radius * np.exp(-epoch / time_constant)
            radius = max(radius, 0.5)

            epoch_error = 0.0
            # Перемішування
            indices = np.random.permutation(n)

            for idx in indices:
                x = X[idx]
                # BMU
                bmu = self._find_bmu(x)
                epoch_error += self._distance(x, bmu[0], bmu[1])

                # Оновлення ваг
                for i in range(self.map_rows):
                    for j in range(self.map_cols):
                        h = self._neighborhood_func(bmu, i, j, radius)
                        if h > 0:
                            self.weights[i, j] += lr * h * (x - self.weights[i, j])

            self.errors.append(epoch_error / n)

        return self

    def predict(self, X):
        """Класифікація — повертає індекси BMU для кожного вхідного вектора"""
        labels = []
        for x in X:
            bmu = self._find_bmu(x)
            labels.append(bmu[0] * self.map_cols + bmu[1])
        return np.array(labels)

    def get_class_map(self, X, y):
        """Будує карту класів — для кожного нейрону визначає домінуючий клас"""
        votes = np.full((self.map_rows, self.map_cols, NUM_CLASSES), 0, dtype=int)
        for xi, yi in zip(X, y):
            bmu = self._find_bmu(xi)
            votes[bmu[0], bmu[1], int(yi)] += 1
        class_map = np.argmax(votes, axis=2)
        # Порожні нейрони
        has_data = votes.sum(axis=2) > 0
        class_map[~has_data] = -1
        return class_map

    def classification_error(self, X, y):
        """Обчислення похибки класифікації (%)"""
        class_map = self.get_class_map(X, y)
        correct = 0
        for xi, yi in zip(X, y):
            bmu = self._find_bmu(xi)
            if class_map[bmu[0], bmu[1]] == int(yi):
                correct += 1
        return 1.0 - correct / len(y)

# Візуалізація

COLORS = ['#4e79a7', '#f28e2b', '#59a14f', '#e15759', '#b07aa1']
CMAP = ListedColormap(COLORS + ['#cccccc'])

def plot_class_map(som, X, y, title="Карта класів Кохонена"):
    """Відображає карту класів (U-matrix style)"""
    class_map = som.get_class_map(X, y)
    fig, ax = plt.subplots(figsize=(7, 6))
    display_map = class_map.copy().astype(float)
    display_map[display_map == -1] = NUM_CLASSES  # сірий для порожніх

    im = ax.imshow(display_map, cmap=CMAP, vmin=0, vmax=NUM_CLASSES, aspect='auto')

    # Підписи
    for i in range(som.map_rows):
        for j in range(som.map_cols):
            cls = class_map[i, j]
            lbl = CLASS_NAMES[cls][:6] if cls >= 0 else "—"
            ax.text(j, i, lbl, ha='center', va='center', fontsize=6.5,
                    color='white' if cls >= 0 else '#666666', fontweight='bold')

    patches = [mpatches.Patch(color=COLORS[i], label=CLASS_NAMES[i]) for i in range(NUM_CLASSES)]
    patches.append(mpatches.Patch(color='#cccccc', label='Немає даних'))
    ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("Стовпець нейрона")
    ax.set_ylabel("Рядок нейрона")
    plt.tight_layout()
    return fig

def plot_learning_curve(errors_rect, errors_gauss, title="Крива навчання"):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(errors_rect, label='Прямокутне сусідство', color='#4e79a7', linewidth=2)
    ax.plot(errors_gauss, label='Гаусове сусідство', color='#e15759', linewidth=2)
    ax.set_xlabel("Епоха")
    ax.set_ylabel("Середня квантизаційна помилка")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig

def plot_error_vs_lr(lr_values, errors_rect, errors_gauss, title="Похибка vs Коефіцієнт навчання"):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(lr_values, errors_rect, 'o-', label='Прямокутне', color='#4e79a7', linewidth=2)
    ax.plot(lr_values, errors_gauss, 's-', label='Гаусове', color='#e15759', linewidth=2)
    ax.set_xlabel("Коефіцієнт навчання (η)")
    ax.set_ylabel("Похибка класифікації")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig

def plot_error_vs_samples(sample_sizes, errors_rect, errors_gauss, title="Похибка vs Обсяг вибірки"):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(sample_sizes, errors_rect, 'o-', label='Прямокутне', color='#4e79a7', linewidth=2)
    ax.plot(sample_sizes, errors_gauss, 's-', label='Гаусове', color='#e15759', linewidth=2)
    ax.set_xlabel("Кількість прикладів на клас")
    ax.set_ylabel("Похибка класифікації")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig

# Основна програма

def main():
    print("=" * 60)
    print("  Лабораторна робота №2: Двовимірна карта Кохонена")
    print("  Предметна галузь: Класифікація нерухомості")
    print("=" * 60)

    # Дані
    X, y = generate_dataset(NUM_SAMPLES_PER_CLASS)
    X_norm, X_min, X_max = normalize(X)
    print(f"\nНавчальна вибірка: {len(X)} об'єктів, {NUM_FEATURES} ознак, {NUM_CLASSES} класів")
    print(f"Класи: {', '.join(CLASS_NAMES)}\n")

    # Прямокутне сусідство
    print("Навчання з ПРЯМОКУТНИМ сусідством...")
    som_rect = KohonenSOM(map_rows=5, map_cols=5, neighborhood='rectangular',
                          n_epochs=300, lr_init=0.5)
    som_rect.fit(X_norm)
    err_rect = som_rect.classification_error(X_norm, y)
    print(f"  Похибка класифікації: {err_rect*100:.2f}%")

    # Гаусове сусідство
    print("Навчання з ГАУСОВИМ сусідством...")
    som_gauss = KohonenSOM(map_rows=5, map_cols=5, neighborhood='gaussian',
                           n_epochs=300, lr_init=0.5)
    som_gauss.fit(X_norm)
    err_gauss = som_gauss.classification_error(X_norm, y)
    print(f"  Похибка класифікації: {err_gauss*100:.2f}%\n")

    # Рис. 1
    fig1 = plot_class_map(som_rect, X_norm, y,
                          "Рис. 1 – Карта класів (прямокутне сусідство)")
    fig1.savefig("fig1_class_map_rect.png", dpi=150, bbox_inches='tight')
    print("Збережено: fig1_class_map_rect.png")

    # Рис. 2
    fig2 = plot_class_map(som_gauss, X_norm, y,
                          "Рис. 2 – Карта класів (гаусове сусідство)")
    fig2.savefig("fig2_class_map_gauss.png", dpi=150, bbox_inches='tight')
    print("Збережено: fig2_class_map_gauss.png")

    # Рис. 3
    fig3 = plot_learning_curve(som_rect.errors, som_gauss.errors,
                               "Рис. 3 – Крива навчання (порівняння алгоритмів)")
    fig3.savefig("fig3_learning_curve.png", dpi=150, bbox_inches='tight')
    print("Збережено: fig3_learning_curve.png")

    # Дослідження 1
    print("\n--- Дослідження: залежність від коефіцієнта навчання ---")
    lr_values = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    lr_err_rect, lr_err_gauss = [], []

    for lr in lr_values:
        s1 = KohonenSOM(map_rows=5, map_cols=5, neighborhood='rectangular',
                        n_epochs=200, lr_init=lr)
        s1.fit(X_norm)
        lr_err_rect.append(s1.classification_error(X_norm, y))

        s2 = KohonenSOM(map_rows=5, map_cols=5, neighborhood='gaussian',
                        n_epochs=200, lr_init=lr)
        s2.fit(X_norm)
        lr_err_gauss.append(s2.classification_error(X_norm, y))
        print(f"  lr={lr:.1f}  rect={lr_err_rect[-1]*100:.2f}%  gauss={lr_err_gauss[-1]*100:.2f}%")

    fig4 = plot_error_vs_lr(lr_values, lr_err_rect, lr_err_gauss,
                            "Рис. 4 – Похибка класифікації залежно від η")
    fig4.savefig("fig4_error_vs_lr.png", dpi=150, bbox_inches='tight')
    print("Збережено: fig4_error_vs_lr.png")

    # Дослідження 2
    print(f"\n--- Порівняння алгоритмів ---")
    print(f"  Прямокутне сусідство: {err_rect*100:.2f}%")
    print(f"  Гаусове сусідство:    {err_gauss*100:.2f}%")

    # Дослідження 3
    print("\n--- Дослідження: залежність від обсягу вибірки ---")
    sample_sizes = [5, 8, 10, 12, 15, 20]
    sz_err_rect, sz_err_gauss = [], []

    for n in sample_sizes:
        Xi, yi = generate_dataset(n)
        Xn, _, _ = normalize(Xi)

        s1 = KohonenSOM(map_rows=5, map_cols=5, neighborhood='rectangular',
                        n_epochs=200, lr_init=0.5)
        s1.fit(Xn)
        sz_err_rect.append(s1.classification_error(Xn, yi))

        s2 = KohonenSOM(map_rows=5, map_cols=5, neighborhood='gaussian',
                        n_epochs=200, lr_init=0.5)
        s2.fit(Xn)
        sz_err_gauss.append(s2.classification_error(Xn, yi))
        print(f"  n={n:3d}  rect={sz_err_rect[-1]*100:.2f}%  gauss={sz_err_gauss[-1]*100:.2f}%")

    fig5 = plot_error_vs_samples(sample_sizes, sz_err_rect, sz_err_gauss,
                                 "Рис. 5 – Похибка класифікації залежно від обсягу вибірки")
    fig5.savefig("fig5_error_vs_samples.png", dpi=150, bbox_inches='tight')
    print("Збережено: fig5_error_vs_samples.png")

    print("\nВсі рисунки збережено.")
    plt.show()

if __name__ == "__main__":
    main()
