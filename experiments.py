"""Формирование таблиц, графиков и историй экспериментов лабораторной № 2."""

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from lab2 import (brent_search, dichotomy_search, fibonacci_search,
                  g_nonunimodal, golden_section_search, grid_search,
                  make_functions, minimum_data)

TABLES, PLOTS, HISTORIES = (ROOT / "results" / p for p in ("tables", "plots", "histories"))
for folder in (TABLES, PLOTS, HISTORIES):
    folder.mkdir(parents=True, exist_ok=True)

A, B, C, R = -2., 2., .37, .4
EPS = (1e-2, 1e-4, 1e-6)
BUDGETS = (10, 20, 40)
METHODS = {"Сетка": grid_search, "Дихотомия": dichotomy_search,
           "Золотое сечение": golden_section_search, "Фибоначчи": fibonacci_search}


def save_history(name, result):
    data = result.as_dict()
    data["interval"] = list(data["interval"])
    (HISTORIES / f"{name}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def row(section, fname, method, control, result, errors=None, extra=None):
    a, b = result.interval
    out = {"Раздел": section, "Функция": fname, "Метод": method,
           "Точность_или_бюджет": control, "N_f": result.n_f,
           "Итерации": result.iterations, "a_final": a, "b_final": b,
           "L_final": b-a, "x_hat": result.x, "f_x_hat": result.fx,
           "Причина_остановки": result.stop_reason,
           "E_x": errors[0] if errors else None,
           "E_f": errors[1] if errors else None}
    if extra:
        out.update(extra)
    return out


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=180)
    plt.close(fig)


def interval_plots():
    f = lambda x: (x-C)**2
    traces = {}

    a, b, delta, lengths = A, B, .01, [B-A]
    for _ in range(35):
        m = (a+b)/2
        c, d = m-delta, m+delta
        if f(c) <= f(d): b = d
        else: a = c
        lengths.append(b-a)
    traces["Дихотомия"] = lengths

    a, b = A, B
    t = (math.sqrt(5)-1)/2
    c, d = a+(1-t)*(b-a), a+t*(b-a)
    fc, fd, lengths = f(c), f(d), [b-a]
    for _ in range(35):
        if fc <= fd:
            b, d, fd = d, c, fc
            c, fc = a+(1-t)*(b-a), f(a+(1-t)*(b-a))
        else:
            a, c, fc = c, d, fd
            d, fd = a+t*(b-a), f(a+t*(b-a))
        lengths.append(b-a)
    traces["Золотое сечение"] = lengths

    n, fib = 45, [0, 1]
    while len(fib) <= n: fib.append(fib[-1]+fib[-2])
    a, b = A, B
    c, d = a+fib[n-2]/fib[n]*(b-a), a+fib[n-1]/fib[n]*(b-a)
    fc, fd, m, lengths = f(c), f(d), n, [b-a]
    while m > 4 and len(lengths) < 36:
        if fc <= fd:
            b, d, fd = d, c, fc
            m -= 1
            c = a+fib[m-2]/fib[m]*(b-a); fc = f(c)
        else:
            a, c, fc = c, d, fd
            m -= 1
            d = a+fib[m-1]/fib[m]*(b-a); fd = f(d)
        lengths.append(b-a)
    traces["Фибоначчи"] = lengths

    pd.DataFrame([{"Метод": name, "k": k, "L_k": L,
                   "r_k": None if k == 0 else L/seq[k-1]}
                  for name, seq in traces.items() for k, L in enumerate(seq)]).to_csv(
                      TABLES / "section3_interval_sequences.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, seq in traces.items(): ax.plot(range(len(seq)), seq, "o-", ms=2.5, label=name)
    ax.set(yscale="log", xlabel="Номер итерации k", ylabel="Длина интервала L_k",
           title="Изменение длины интервала неопределённости")
    ax.grid(True, which="both", alpha=.3); ax.legend()
    save_plot(fig, "section3_interval_length.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, seq in traces.items():
        ax.plot(range(1, len(seq)), [seq[i]/seq[i-1] for i in range(1, len(seq))],
                "o-", ms=2.5, label=name)
    ax.axhline((math.sqrt(5)-1)/2, ls="--", label="Коэффициент золотого сечения")
    ax.set(xlabel="Номер итерации k", ylabel="r_k = L_(k+1) / L_k",
           title="Отношение соседних длин интервала")
    ax.grid(True, alpha=.3); ax.legend()
    save_plot(fig, "section3_interval_ratio.png")


def run_accuracy(functions):
    rows, plotted = [], []
    for fname, f in functions.items():
        for eps in EPS:
            for name, method in METHODS.items():
                kw = {"eps": eps}
                if method is dichotomy_search: kw["delta"] = eps/2
                result = method(f, A, B, max_nodes=100_000, **kw) if method is grid_search else method(f, A, B, **kw)
                errors = None if result.x is None else minimum_data(fname, result.x, C, R)[1:]
                item = row("4.2", fname, name, eps, result, errors,
                           {"Теоретическое_число_узлов": result.metadata.get("theoretical_nodes")})
                rows.append(item)
                if result.x is not None: plotted.append(item)
                save_history(f"accuracy_{fname}_{name.replace(' ', '_')}_{eps:.0e}", result)
    df = pd.DataFrame(rows); df.to_csv(TABLES / "section4_accuracy.csv", index=False)
    return df, pd.DataFrame(plotted)


def run_budgets(functions):
    rows = []
    for fname in ("f3", "f6"):
        for budget in BUDGETS:
            for name, method in METHODS.items():
                result = method(functions[fname], A, B, budget=budget)
                item = row("4.3", fname, name, budget, result,
                           minimum_data(fname, result.x, C, R)[1:])
                rows.append(item)
                save_history(f"budget_{fname}_{name.replace(' ', '_')}_{budget}", result)
    df = pd.DataFrame(rows); df.to_csv(TABLES / "section4_budgets.csv", index=False)
    return df


def run_special_cases():
    cases = {"f0(x)=1": lambda x: 1., "f(x)=(x-2)^2": lambda x: (x-2)**2}
    rows = []
    for fname, f in cases.items():
        for name, method in METHODS.items():
            kw = {"eps": 1e-4}
            if method is dichotomy_search: kw["delta"] = 5e-5
            result = method(f, A, B, max_nodes=100_000, **kw) if method is grid_search else method(f, A, B, **kw)
            errors = (0., 0.) if fname == "f0(x)=1" else (abs(2-result.x), (result.x-2)**2)
            rows.append(row("4.1", fname, name, 1e-4, result, errors))
            save_history(f"special_{fname}_{name.replace(' ', '_')}", result)
    pd.DataFrame(rows).to_csv(TABLES / "section4_special_cases.csv", index=False)


def section4_plots(accuracy, plotted, budgets):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    for ax, fname in zip(axes.flat, make_functions(C, R)):
        sub = plotted[plotted["Функция"] == fname]
        for name in METHODS:
            curve = sub[(sub["Метод"] == name)].sort_values("Точность_или_бюджет")
            ax.plot(curve["Точность_или_бюджет"], curve["N_f"], "o-", label=name)
        limited = accuracy[(accuracy["Функция"] == fname) & (accuracy["Метод"] == "Сетка") &
                           (accuracy["Причина_остановки"] == "grid_limit")]
        if not limited.empty:
            ax.scatter(limited["Точность_или_бюджет"], limited["Теоретическое_число_узлов"],
                       marker="X", facecolors="none", edgecolors="black", label="Сетка: оценка")
        ax.set(xscale="log", yscale="log", title=fname,
               xlabel="Требуемая точность ε_x", ylabel="Число вычислений N_f")
        ax.grid(True, which="both", alpha=.25)
    axes[0, 0].legend(fontsize=8); fig.suptitle("Зависимость числа вычислений от точности")
    save_plot(fig, "section4_Nf_vs_epsilon.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for fname in ("f3", "f6"):
        for name in METHODS:
            s = budgets[(budgets["Функция"] == fname) & (budgets["Метод"] == name)]
            ax.plot(s["N_f"], s["L_final"], "o-", label=f"{fname}, {name}")
    ax.set(xlabel="Число вычислений N_f", ylabel="Итоговая длина интервала L_k",
           title="Итоговая длина интервала в зависимости от затрат")
    ax.grid(True, alpha=.3); ax.legend(fontsize=7, ncol=2)
    save_plot(fig, "section4_length_vs_cost.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, title in zip(axes, ("E_x", "E_f"),
                                 ("Ошибка по координате", "Ошибка по значению функции")):
        for fname in ("f3", "f6"):
            for name in METHODS:
                s = budgets[(budgets["Функция"] == fname) & (budgets["Метод"] == name)]
                ax.plot(s["N_f"], s[metric], "o-", label=f"{fname}, {name}")
        ax.set(xlabel="Число вычислений N_f", ylabel=metric, title=title)
        ax.grid(True, alpha=.3)
    axes[1].legend(fontsize=7, ncol=2); fig.suptitle("Ошибки результата в зависимости от затрат")
    save_plot(fig, "section4_errors_vs_cost.png")


def run_nonunimodal():
    rows, x_star = [], 1.2
    for label, (a, b) in {"[-2,2]": (-2., 2.), "[0.5,2]": (.5, 2.)}.items():
        for name, method in METHODS.items():
            kw = {"eps": 1e-4}
            if method is dichotomy_search: kw["delta"] = 5e-5
            result = method(g_nonunimodal, a, b, max_nodes=100_000, **kw) if method is grid_search else method(g_nonunimodal, a, b, **kw)
            excluded = next((h for h in result.history if h.get("kind") == "iteration" and
                             not h["a_after"] <= x_star <= h["b_after"]), None)
            info = "нет" if excluded is None else json.dumps(
                {k: excluded.get(k) for k in ("iteration", "c", "d", "fc", "fd", "decision", "a_after", "b_after")},
                ensure_ascii=False)
            rows.append(row("5", "g", name, f"{label}; eps=1e-4", result,
                             (abs(result.x-x_star), g_nonunimodal(result.x)),
                             {"Отрезок": label, "Первое_исключение_глобального_минимума": info}))
            save_history(f"nonunimodal_{label}_{name.replace(' ', '_')}", result)
    pd.DataFrame(rows).to_csv(TABLES / "section5_nonunimodal.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (a, b), label in zip(axes, ((-2, 2), (.5, 2)), ("[-2,2]", "[0.5,2]")):
        x = np.linspace(a, b, 1600)
        ax.plot(x, [g_nonunimodal(float(t)) for t in x])
        ax.set(xlabel="x", ylabel="g(x)", title=f"g(x) на отрезке {label}")
        ax.grid(True, alpha=.3)
    save_plot(fig, "section5_nonunimodal_function.png")


def run_scaling(functions):
    import mpmath as mp
    mp.mp.dps = 80
    rows = []
    for fname in ("f3", "f5"):
        power = 2 if fname == "f3" else 4
        base = golden_section_search(functions[fname], A, B, eps=1e-6)
        base_steps = [h for h in base.history if h.get("kind") == "iteration"]
        base_decisions = [h["decision"] for h in base_steps]
        for scale in (1e-12, 1., 1e12):
            for shift in (0., 1e16):
                f = lambda x, s=scale, q=shift, p=power: s*(x-C)**p+q
                result = golden_section_search(f, A, B, eps=1e-6)
                steps = [h for h in result.history if h.get("kind") == "iteration"]
                decisions = [h["decision"] for h in steps]
                first = next((i for i, pair in enumerate(zip(base_decisions, decisions), 1)
                              if pair[0] != pair[1]), None)
                if first is None and len(base_decisions) != len(decisions):
                    first = min(len(base_decisions), len(decisions))+1
                mp_order = None
                if first is not None and first <= len(steps):
                    h = steps[first-1]
                    c, d = mp.mpf(str(h["c"])), mp.mpf(str(h["d"]))
                    fc = mp.mpf(str(scale))*(c-mp.mpf(str(C)))**power+mp.mpf(str(shift))
                    fd = mp.mpf(str(scale))*(d-mp.mpf(str(C)))**power+mp.mpf(str(shift))
                    mp_order = "<=" if fc <= fd else ">"
                _, ex, ef = minimum_data(fname, result.x, C, R)
                rows.append({"Функция": fname, "A": scale, "B": shift,
                             "x_hat": result.x, "a_final": result.interval[0],
                             "b_final": result.interval[1], "N_f": result.n_f,
                             "E_x_исходная": ex, "E_f_исходная": ef,
                             "x_hat_базовая": base.x, "a_базовая": base.interval[0],
                             "b_базовая": base.interval[1],
                             "Первое_расхождение_решений": first,
                             "Сравнение_mp_в_первой_расходящейся_точке": mp_order,
                             "Останов": result.stop_reason})
                save_history(f"scaling_{fname}_A{scale:.0e}_B{shift:.0e}", result)
    pd.DataFrame(rows).to_csv(TABLES / "section6_scaling.csv", index=False)


def run_brent(functions):
    rows, steps = [], []
    for fname in ("f3", "f4", "f5"):
        for eps in (1e-4, 1e-6):
            brent = brent_search(functions[fname], A, B, eps=eps)
            golden = golden_section_search(functions[fname], A, B, eps=eps)
            _, exb, efb = minimum_data(fname, brent.x, C, R)
            _, exg, efg = minimum_data(fname, golden.x, C, R)
            Lb, Lg = brent.interval[1]-brent.interval[0], golden.interval[1]-golden.interval[0]
            rows.append({"Функция": fname, "epsilon_x": eps,
                         "Брент_x": brent.x, "Брент_a": brent.interval[0], "Брент_b": brent.interval[1],
                         "Брент_L": Lb, "Брент_N_f": brent.n_f, "Брент_итерации": brent.iterations,
                         "Брент_E_x": exb, "Брент_E_f": efb,
                         "Брент_параболических_шагов": brent.metadata["parabolic_steps"],
                         "Брент_золотых_шагов": brent.metadata["golden_steps"],
                         "Золотое_x": golden.x, "Золотое_a": golden.interval[0],
                         "Золотое_b": golden.interval[1], "Золотое_L": Lg,
                         "Золотое_N_f": golden.n_f, "Золотое_итерации": golden.iterations,
                         "Золотое_E_x": exg, "Золотое_E_f": efg,
                         "Критерий_остановки": "L_k <= 2*epsilon_x"})
            save_history(f"brent_{fname}_{eps:.0e}", brent)
            save_history(f"brent_golden_{fname}_{eps:.0e}", golden)
            steps.extend({"Функция": fname, "epsilon_x": eps, **h}
                         for h in brent.history if h.get("kind") == "iteration")
    pd.DataFrame(rows).to_csv(TABLES / "section7_brent_comparison.csv", index=False)
    pd.DataFrame(steps).to_csv(TABLES / "section7_brent_steps.csv", index=False)


def main():
    functions = make_functions(C, R)
    accuracy, plotted = run_accuracy(functions)
    budgets = run_budgets(functions)
    run_special_cases()
    section4_plots(accuracy, plotted, budgets)
    run_nonunimodal()
    run_scaling(functions)
    run_brent(functions)
    interval_plots()
    print(f"Готово. Таблицы: {TABLES}; графики: {PLOTS}; истории: {HISTORIES}")
    print("Сеточных запусков, остановленных по лимиту:",
          (accuracy["Причина_остановки"] == "grid_limit").sum())


if __name__ == "__main__":
    main()
