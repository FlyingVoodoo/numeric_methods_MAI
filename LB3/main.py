import argparse
from math import atan, prod
from pathlib import Path


def lagrange_coefficients(xs, ys):
    return [
        y / prod(x - other for j, other in enumerate(xs) if j != i)
        for i, (x, y) in enumerate(zip(xs, ys))
    ]


def lagrange(xs, coefficients, x):
    return sum(
        c * prod(x - other for j, other in enumerate(xs) if j != i)
        for i, c in enumerate(coefficients)
    )


def divided_differences(xs, ys):
    coefficients = list(ys)
    for order in range(1, len(xs)):
        for i in range(len(xs) - 1, order - 1, -1):
            coefficients[i] = (coefficients[i] - coefficients[i - 1]) / (xs[i] - xs[i - order])
    return coefficients


def newton(xs, coefficients, x):
    value = coefficients[-1]
    for i in range(len(coefficients) - 2, -1, -1):
        value = coefficients[i] + (x - xs[i]) * value
    return value


def tridiagonal(lower, diagonal, upper, rhs):
    diagonal, rhs = list(diagonal), list(rhs)
    for i in range(1, len(diagonal)):
        factor = lower[i - 1] / diagonal[i - 1]
        diagonal[i] -= factor * upper[i - 1]
        rhs[i] -= factor * rhs[i - 1]
    answer = [0.0] * len(diagonal)
    answer[-1] = rhs[-1] / diagonal[-1]
    for i in range(len(answer) - 2, -1, -1):
        answer[i] = (rhs[i] - upper[i] * answer[i + 1]) / diagonal[i]
    return answer


def natural_spline(xs, ys):
    h = [right - left for left, right in zip(xs, xs[1:])]
    slope = [(right - left) / step for left, right, step in zip(ys, ys[1:], h)]
    diagonal = [2 * (left + right) for left, right in zip(h, h[1:])]
    rhs = [6 * (right - left) for left, right in zip(slope, slope[1:])]
    second = [0.0] + tridiagonal(h[1:-1], diagonal, h[1:-1], rhs) + [0.0]
    return [
        (ys[i], slope[i] - step * (2 * second[i] + second[i + 1]) / 6,
         second[i] / 2, (second[i + 1] - second[i]) / (6 * step))
        for i, step in enumerate(h)
    ]


def gaussian_elimination(matrix, rhs):
    rows = [list(row) + [value] for row, value in zip(matrix, rhs)]
    n = len(rows)
    for i in range(n):
        pivot = max(range(i, n), key=lambda j: abs(rows[j][i]))
        rows[i], rows[pivot] = rows[pivot], rows[i]
        for j in range(i + 1, n):
            factor = rows[j][i] / rows[i][i]
            for k in range(i, n + 1):
                rows[j][k] -= factor * rows[i][k]
    answer = [0.0] * n
    for i in range(n - 1, -1, -1):
        answer[i] = (rows[i][-1] - sum(rows[i][j] * answer[j] for j in range(i + 1, n))) / rows[i][i]
    return answer


def least_squares(xs, ys, degree):
    moments = [sum(x**k for x in xs) for k in range(2 * degree + 1)]
    matrix = [[moments[i + j] for j in range(degree + 1)] for i in range(degree + 1)]
    rhs = [sum(y * x**i for x, y in zip(xs, ys)) for i in range(degree + 1)]
    return gaussian_elimination(matrix, rhs)


def polynomial(coefficients, x):
    value = 0.0
    for coefficient in reversed(coefficients):
        value = coefficient + x * value
    return value


def integrand(x):
    return x**2 / (x**2 + 16)


def integrate(f, a, b, h):
    n = round((b - a) / h)
    if n % 2:
        raise ValueError("Для метода Симпсона нужно чётное число подынтервалов")
    values = [f(a + i * h) for i in range(n + 1)]
    midpoint = h * sum(f(a + (i + 0.5) * h) for i in range(n))
    trapezoid = h * ((values[0] + values[-1]) / 2 + sum(values[1:-1]))
    simpson = h / 3 * (values[0] + values[-1] + 4 * sum(values[1:-1:2]) + 2 * sum(values[2:-1:2]))
    return midpoint, trapezoid, simpson


def make_plot(xs, ys, fits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    grid = [xs[0] + i * (xs[-1] - xs[0]) / 400 for i in range(401)]
    ax.scatter(xs, ys, color="black", label="Табличная функция")
    ax.plot(xs, ys, color="black", alpha=0.35, linewidth=1)
    for degree, coefficients in enumerate(fits, start=1):
        ax.plot(grid, [polynomial(coefficients, x) for x in grid],
                linestyle="--" if degree == 2 else "-", label=f"МНК, степень {degree}")
    ax.set(xlabel="x", ylabel="y", title="3.3. Приближение табличной функции")
    ax.grid(alpha=0.25)
    ax.legend()
    figure.savefig(Path(__file__).with_name("least_squares.png"), dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Лабораторная №3, вариант 10")
    parser.add_argument("--plots", action="store_true", help="перестроить least_squares.png (matplotlib)")
    args = parser.parse_args()

    target = -0.5
    exact = atan(target)
    print(f"3.1. Интерполяция arctan(x), x* = {target:g}, f(x*) = {exact:.10f}")
    for label, xs in (("а", [-3, -1, 1, 3]), ("б", [-3, 0, 1, 3])):
        ys = [atan(x) for x in xs]
        lc = lagrange_coefficients(xs, ys)
        nc = divided_differences(xs, ys)
        print(f"  {label}) узлы {xs}")
        for name, coefficients, value in (
            ("Лагранж", lc, lagrange(xs, lc, target)),
            ("Ньютон", nc, newton(xs, nc, target)),
        ):
            print(f"    {name}: коэффициенты {', '.join(f'{c:.8g}' for c in coefficients)}")
            print(f"    P(x*) = {value:.10f}, |ошибка| = {abs(value - exact):.6g}")

    xs = [-3, -1, 1, 3, 5]
    ys = [-1.2490, -0.78540, 0.78540, 1.2490, 1.3734]
    spline = natural_spline(xs, ys)
    print("\n3.2. Натуральный кубический сплайн")
    for left, right, coefficients in zip(xs, xs[1:], spline):
        print(f"  [{left:2}, {right:2}]: a, b, c, d = {', '.join(f'{c:.8g}' for c in coefficients)}")
        if left <= target < right:
            print(f"  S({target:g}) = {polynomial(coefficients, target - left):.10f}")

    xs = [-5, -3, -1, 1, 3, 5]
    ys = [-1.3734, -1.249, -0.7854, 0.7854, 1.249, 1.3734]
    fits = [least_squares(xs, ys, degree) for degree in (1, 2)]
    print("\n3.3. Метод наименьших квадратов")
    for degree, coefficients in enumerate(fits, start=1):
        sse = sum((y - polynomial(coefficients, x))**2 for x, y in zip(xs, ys))
        print(f"  Степень {degree}: коэффициенты {', '.join(f'{c:.8g}' for c in coefficients)}, SSE = {sse:.10f}")
    if args.plots:
        make_plot(xs, ys, fits)

    print("\n3.4. Численное дифференцирование в x* = 1")
    # Используем три соседних узла из таблицы с шагом 0.5.
    left, center, right = 0.97943, 1.8415, 2.4975
    h = 0.5
    print(f"  y' ≈ {(right - left) / (2 * h):.10f}")
    print(f"  y'' ≈ {(right - 2 * center + left) / h**2:.10f}")

    print("\n3.5. Интеграл x²/(x² + 16) на [0, 2]")
    exact = 2 - 4 * atan(0.5)
    print(f"  Точное значение: {exact:.10f}")

    coarse = integrate(integrand, 0, 2, 0.5)
    fine = integrate(integrand, 0, 2, 0.25)
    print(f"  {'Метод':14} {'h = 0.5':>12} {'h = 0.25':>12} {'Оценка РР':>12} {'Уточнённое':>12}")
    for name, p, big, small in zip(("Прямоугольники", "Трапеции", "Симпсон"), (2, 2, 4), coarse, fine):
        correction = (small - big) / (2**p - 1)
        print(f"  {name:14} {big:12.9f} {small:12.9f} {abs(correction):12.3e} {small + correction:12.9f}")


if __name__ == "__main__":
    main()
