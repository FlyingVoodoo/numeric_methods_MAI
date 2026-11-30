import argparse
from math import cos, isfinite, sin
from pathlib import Path


def f(x):
    return sin(x) - 2 * x**2 + 0.5


def scalar_iteration(point):
    x, = point
    return (x + f(x) / 2.5,)


def scalar_newton(point):
    x, = point
    return (x - f(x) / (cos(x) - 4 * x),)


def system(point):
    x, y = point
    return x - cos(y) - 1, y - sin(x) - 1


def system_iteration(point):
    x, y = point
    return 1 + cos(y), 1 + sin(x)


def system_newton(point):
    x, y = point
    f1, f2 = system(point)
    # J = [[1, sin(y)], [-cos(x), 1]]. J * delta = -F.
    a, b = sin(y), -cos(x)
    determinant = 1 - a * b
    return x + (a * f2 - f1) / determinant, y + (b * f1 - f2) / determinant


def distance(first, second):
    return max(abs(x - y) for x, y in zip(first, second))


def solve(step, residual, start, eps, q=None):
    history = [(start, None, residual(start))]
    point = start
    for _ in range(10_000):
        next_point = step(point)
        change = distance(next_point, point)
        estimate = q / (1 - q) * change if q is not None else change
        error = residual(next_point)
        history.append((next_point, estimate, error))
        if estimate <= eps and error <= eps:
            return history
        if change == 0:
            break
        point = next_point
    raise ArithmeticError("Заданная точность не достигнута")


def print_history(name, history, reference):
    print(f"\n{name} · {len(history) - 1} итераций")
    print("  k  приближение                    оценка/шаг     невязка     ошибка")
    for k, (point, estimate, residual) in enumerate(history):
        coords = ", ".join(f"{x:.10f}" for x in point)
        bound = "-" if estimate is None else f"{estimate:.3e}"
        print(f"{k:3d}  {coords:28s} {bound:>11s}  {residual:10.3e}  {distance(point, reference):10.3e}")


def make_plots(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")

    ax = axes[0][0]
    xs = [i / 1000 for i in range(1201)]
    ax.plot(xs, [f(x) for x in xs], label="sin(x) − 2x² + 0.5")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvspan(0.7, 0.85, color="tab:blue", alpha=0.12)
    ax.scatter([0.775], [0], color="black", label="Начальное x₀ = 0.775")
    ax.set(xlabel="x", title="2.1. Положительный корень")
    ax.legend()

    ax = axes[0][1]
    xs = [0.6 + i / 1000 for i in range(501)]
    ys = [1.45 + i / 1000 for i in range(551)]
    ax.plot([1 + cos(y) for y in ys], ys, label="x₁ = 1 + cos(x₂)")
    ax.plot(xs, [1 + sin(x) for x in xs], label="x₂ = 1 + sin(x₁)")
    ax.scatter([0.85], [1.75], color="black", label="Начальное (0.85, 1.75)")
    ax.set(xlabel="x₁", ylabel="x₂", title="2.2. Пересечение кривых")
    ax.legend()

    for ax, (histories, reference), title in zip(axes[1], results, ("2.1", "2.2")):
        for name, history in histories:
            errors = [distance(point, reference) for point, _, _ in history]
            positive = [(i, error) for i, error in enumerate(errors) if error > 0]
            ax.semilogy(*zip(*positive), ".-", label=name)
        ax.set(xlabel="Итерация", ylabel="Ошибка", title=f"{title}. Сходимость")
        ax.legend()

    for ax in axes.flat:
        ax.grid(alpha=0.25)
    figure.savefig(Path(__file__).with_name("plots.png"), dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Лабораторная №2, вариант 10")
    parser.add_argument("--eps", type=float, default=1e-8, help="точность вычислений")
    parser.add_argument("--plots", action="store_true", help="перестроить plots.png (matplotlib)")
    args = parser.parse_args()
    if not isfinite(args.eps) or args.eps <= 0:
        parser.error("--eps должна быть конечным положительным числом")

    problems = (
        ("2.1", (0.775,), scalar_iteration, scalar_newton, lambda p: abs(f(*p)), 0.2),
        ("2.2", (0.85, 1.75), system_iteration, system_newton,
         lambda p: max(map(abs, system(p))), sin(1.65)),
    )
    results = []
    try:
        for task, start, iteration, newton, residual, q in problems:
            reference = solve(newton, residual, start, 1e-14)[-1][0]
            histories = [
                ("Простая итерация", solve(iteration, residual, start, args.eps, q)),
                ("Метод Ньютона", solve(newton, residual, start, args.eps)),
            ]
            print(f"\n{task}. Начальное приближение {start}")
            print("Опорное решение:", ", ".join(f"{x:.14f}" for x in reference))
            for name, history in histories:
                print_history(name, history, reference)
            results.append((histories, reference))
    except ArithmeticError as exc:
        parser.error(str(exc))

    if args.plots:
        make_plots(results)


if __name__ == "__main__":
    main()
