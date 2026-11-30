import argparse
from math import cos, exp, isclose, isfinite, sin, tan


def add_scaled(state, derivative, scale):
    return tuple(value + scale * change for value, change in zip(state, derivative))


def rk4_step(rhs, x, state, h):
    k1 = rhs(x, state)
    k2 = rhs(x + h / 2, add_scaled(state, k1, h / 2))
    k3 = rhs(x + h / 2, add_scaled(state, k2, h / 2))
    k4 = rhs(x + h, add_scaled(state, k3, h))
    average = tuple((a + 2 * b + 2 * c + d) / 6 for a, b, c, d in zip(k1, k2, k3, k4))
    return add_scaled(state, average, h)


def euler(rhs, grid, start, h):
    states = [start]
    for x in grid[:-1]:
        states.append(add_scaled(states[-1], rhs(x, states[-1]), h))
    return states


def runge_kutta(rhs, grid, start, h):
    states = [start]
    for x in grid[:-1]:
        states.append(rk4_step(rhs, x, states[-1], h))
    return states


def adams(rhs, grid, start, h):
    states = runge_kutta(rhs, grid[:4], start, h)
    derivatives = [rhs(x, state) for x, state in zip(grid, states)]
    for i in range(3, len(grid) - 1):
        average = tuple(
            (55 * a - 59 * b + 37 * c - 9 * d) / 24
            for a, b, c, d in zip(derivatives[i], derivatives[i - 1],
                                  derivatives[i - 2], derivatives[i - 3])
        )
        states.append(add_scaled(states[-1], average, h))
        derivatives.append(rhs(grid[i + 1], states[-1]))
    return states


def cauchy_rhs(x, state):
    y, z = state
    return z, -tan(x) * z - cos(x)**2 * y


def cauchy_exact(x):
    return sin(sin(x))


def p(x):
    return -(2 * x + 1) / x


def q(x):
    return (x + 1) / x


def boundary_rhs(x, state):
    y, z = state
    return z, -p(x) * z - q(x) * y


def boundary_exact(x):
    return x**2 * exp(x)


def shooting(grid, h):
    left_derivative = 3 * exp(1)
    first = runge_kutta(boundary_rhs, grid, (0, left_derivative), h)
    second = runge_kutta(boundary_rhs, grid, (1, left_derivative), h)
    r0 = first[-1][1] - 2 * first[-1][0]
    r1 = second[-1][1] - 2 * second[-1][0]
    parameter = -r0 / (r1 - r0)
    states = runge_kutta(boundary_rhs, grid, (parameter, left_derivative), h)
    return [y for y, _ in states]


def finite_difference(grid, h):
    lower = [1 - h * p(x) / 2 for x in grid]
    diagonal = [-2 + h**2 * q(x) for x in grid]
    upper = [1 + h * p(x) / 2 for x in grid]
    rhs = [0.0] * len(grid)

    rhs[0] = 2 * h * (3 * exp(1)) * lower[0]
    upper[0] += lower[0]
    diagonal[-1] += 4 * h * upper[-1]
    lower[-1] += upper[-1]

    for i in range(1, len(grid)):
        factor = lower[i] / diagonal[i - 1]
        diagonal[i] -= factor * upper[i - 1]
        rhs[i] -= factor * rhs[i - 1]
    y = [0.0] * len(grid)
    y[-1] = rhs[-1] / diagonal[-1]
    for i in range(len(grid) - 2, -1, -1):
        y[i] = (rhs[i] - upper[i] * y[i + 1]) / diagonal[i]
    return y


def compare(name, method, order, exact, a, n):
    h = 1 / n
    coarse_grid = [a + i * h for i in range(n + 1)]
    fine_grid = [a + i * h / 2 for i in range(2 * n + 1)]
    coarse = method(coarse_grid, h)
    fine = method(fine_grid, h / 2)
    print(f"\n{name} (p = {order})")
    print(f"{'x':>10} {'y(h)':>14} {'y(h/2)':>14} {'Точное y':>14} "
          f"{'Ошибка h':>12} {'Ошибка h/2':>12} {'Оценка РР':>12}")
    max_error = max_rr = 0.0
    for x, big, small in zip(coarse_grid, coarse, fine[::2]):
        reference = exact(x)
        coarse_error = abs(big - reference)
        error = abs(small - reference)
        rr = abs(small - big) / (2**order - 1)
        max_error = max(max_error, error)
        max_rr = max(max_rr, rr)
        print(f"{x:10.5f} {big:14.8f} {small:14.8f} {reference:14.8f} "
              f"{coarse_error:12.3e} {error:12.3e} {rr:12.3e}")
    print(f"  Макс. ошибка на общих узлах {max_error:.3e}, макс. оценка РР {max_rr:.3e}")


def main():
    parser = argparse.ArgumentParser(description="Лабораторная №4, вариант 10")
    parser.add_argument("--h", type=float, default=0.1, help="шаг сетки (по умолчанию 0.1)")
    args = parser.parse_args()
    h = args.h
    if not isfinite(h) or h <= 0 or not isfinite(1 / h):
        parser.error("--h должен быть конечным положительным шагом")
    n = round(1 / h)
    if n < 4 or not isclose(1 / n, h, rel_tol=1e-12):
        parser.error("--h должен делить отрезок длины 1 на целое число частей (не менее 4)")

    print("4.1. Задача Коши на [0, 1], y(0) = 0, y'(0) = 1")
    for name, method, order in (("Эйлер", euler, 1), ("Рунге–Кутта", runge_kutta, 4), ("Адамс", adams, 4)):
        def solution(grid, step):
            return [y for y, _ in method(cauchy_rhs, grid, (0.0, 1.0), step)]

        compare(name, solution, order, cauchy_exact, 0, n)

    print("\n4.2. Краевая задача на [1, 2], y'(1) = 3e, y'(2) − 2y(2) = 0")
    compare("Метод стрельбы", shooting, 4, boundary_exact, 1, n)
    compare("Конечно-разностный метод", finite_difference, 2, boundary_exact, 1, n)


if __name__ == "__main__":
    main()
