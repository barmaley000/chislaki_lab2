"""Самостоятельные алгоритмы поиска минимума для лабораторной № 2."""

from dataclasses import dataclass, field
import math


@dataclass
class SearchResult:
    method: str
    x: float | None
    fx: float | None
    interval: tuple[float, float]
    iterations: int
    n_f: int
    stop_reason: str
    history: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def as_dict(self):
        return {"method": self.method, "x": self.x, "fx": self.fx,
                "interval": self.interval, "iterations": self.iterations,
                "N_f": self.n_f, "stop_reason": self.stop_reason,
                "history": self.history, "metadata": self.metadata}


class Evaluator:
    """Кеширует значения функции и считает только новые вычисления."""
    def __init__(self, f):
        self.f, self.cache = f, {}

    def __call__(self, x):
        x = float(x)
        if x not in self.cache:
            y = float(self.f(x))
            if not math.isfinite(y):
                raise ValueError(f"Неконечное значение функции в x={x}: {y}")
            self.cache[x] = y
        return self.cache[x]

    def has(self, x):
        return float(x) in self.cache

    @property
    def n(self):
        return len(self.cache)


def _start(f, a, b, eps, budget, min_budget=4):
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b) and a < b):
        raise ValueError("Требуется конечный интервал a < b.")
    if (eps is None) == (budget is None):
        raise ValueError("Передайте ровно один параметр: eps или budget.")
    if eps is not None and eps <= 0 or budget is not None and budget < min_budget:
        raise ValueError("Недопустимая точность или бюджет.")
    e = Evaluator(f)
    return a, b, e, e(a), e(b)


def _finish(name, e, a, b, history, reason, metadata=None, final=True):
    x = (a + b) / 2
    fx = e(x) if final else None
    return SearchResult(name, x if final else None, fx, (a, b),
                        sum(h.get("kind") == "iteration" for h in history),
                        e.n, reason, history, metadata or {})


def grid_search(f, a, b, *, eps=None, budget=None, max_nodes=100_000):
    """Равномерная сетка; итоговый интервал ограничивают соседи лучшего узла."""
    a, b, e, _, _ = _start(f, a, b, eps, budget)
    length = b - a
    intervals = max(1, math.ceil(length / eps)) if eps is not None else budget - 2
    n = intervals + 1
    if eps is not None and n > max_nodes:
        return _finish("grid", e, a, b, [], "grid_limit",
                       {"theoretical_nodes": n, "max_nodes": max_nodes}, False)
    points = [a + length * i / intervals for i in range(n)]
    values = [e(x) for x in points]
    history = [{"kind": "grid_sample", "index": i, "x": x, "fx": y}
               for i, (x, y) in enumerate(zip(points, values))]
    j = min(range(n), key=values.__getitem__)
    left, right = points[max(0, j - 1)], points[min(n - 1, j + 1)]
    history.append({"kind": "iteration", "iteration": 1, "a_before": a,
                    "b_before": b, "best_grid_x": points[j],
                    "best_grid_fx": values[j], "a_after": left, "b_after": right})
    ok = eps is not None and right - left <= 2 * eps + 1e-12 * max(1, 2 * eps)
    return _finish("grid", e, left, right, history,
                   "accuracy" if ok else "budget",
                   {"node_count": n, "theoretical_nodes": n,
                    "grid_step": length / intervals, "best_index": j})


def dichotomy_search(f, a, b, *, eps=None, budget=None, delta=None):
    """Дихотомия с фиксированным расстоянием delta от середины."""
    a, b, e, _, _ = _start(f, a, b, eps, budget)
    delta = delta if delta is not None else (eps / 2 if eps is not None else max((b-a)*1e-8, 1e-12))
    if not (math.isfinite(delta) and delta > 0):
        raise ValueError("delta должен быть положительным и конечным.")
    limit, used, history = (None if budget is None else budget - 3), 0, []
    while True:
        if eps is not None and b - a <= 2 * eps:
            reason = "accuracy"
            break
        mid = (a + b) / 2
        c, d = mid - delta, mid + delta
        if not a < c < d < b:
            reason = "rounding"
            break
        new = int(not e.has(c)) + int(not e.has(d))
        if limit is not None and used + new > limit:
            reason = "budget"
            break
        fc, fd = e(c), e(d)
        old_a, old_b = a, b
        if fc <= fd:
            b, decision = d, "left"
        else:
            a, decision = c, "right"
        used += new
        history.append({"kind": "iteration", "iteration": len(history)+1,
                        "a_before": old_a, "b_before": old_b, "c": c, "d": d,
                        "fc": fc, "fd": fd, "decision": decision,
                        "a_after": a, "b_after": b, "delta": delta})
    return _finish("dichotomy", e, a, b, history, reason, {"delta": delta})


def golden_section_search(f, a, b, *, eps=None, budget=None):
    """Золотое сечение с повторным использованием одной пробной точки."""
    a, b, e, _, _ = _start(f, a, b, eps, budget)
    tau = (math.sqrt(5) - 1) / 2
    c, d = a + (1-tau)*(b-a), a + tau*(b-a)
    fc, fd = e(c), e(d)
    limit, used, history = (None if budget is None else budget-3), 2, []
    while True:
        if eps is not None and b-a <= 2*eps:
            reason = "accuracy"
            break
        old_a, old_b = a, b
        if fc <= fd:
            b, d, fd = d, c, fc
            c, decision = a + (1-tau)*(b-a), "left"
            point = c
        else:
            a, c, fc = c, d, fd
            d, decision = a + tau*(b-a), "right"
            point = d
        if not a < c < d < b:
            a, b, reason = old_a, old_b, "rounding"
            break
        new = int(not e.has(point))
        if limit is not None and used + new > limit:
            a, b, reason = old_a, old_b, "budget"
            break
        if decision == "left":
            fc = e(c)
        else:
            fd = e(d)
        used += new
        history.append({"kind": "iteration", "iteration": len(history)+1,
                        "a_before": old_a, "b_before": old_b, "c": c, "d": d,
                        "fc": fc, "fd": fd, "decision": decision,
                        "a_after": a, "b_after": b})
    return _finish("golden", e, a, b, history, reason, {"tau": tau})


def _fib(n):
    f = [0, 1]
    while len(f) <= n:
        f.append(f[-1] + f[-2])
    return f


def fibonacci_search(f, a, b, *, eps=None, budget=None):
    """Поиск Фибоначчи; совпадающую на последнем шаге пробу заменяет соседняя."""
    a, b, e, _, _ = _start(f, a, b, eps, budget, 6)
    if eps is not None:
        n, target = 2, (b-a)/eps
        fib = [0, 1]
        while fib[-1] < target:
            fib.append(fib[-1] + fib[-2])
        n = max(5, len(fib)-1)
    else:
        n = max(5, budget-2)
    F = _fib(n)
    c, d = a + F[n-2]/F[n]*(b-a), a + F[n-1]/F[n]*(b-a)
    fc, fd = e(c), e(d)
    history, m = [], n
    while m > 4:
        old = (a, b, c, d, fc, fd)
        if fc <= fd:
            b, d, fd, decision = d, c, fc, "left"
        else:
            a, c, fc, decision = c, d, fd, "right"
        m -= 1
        if decision == "left":
            c, fc = a + F[m-2]/F[m]*(b-a), e(a + F[m-2]/F[m]*(b-a))
        else:
            d, fd = a + F[m-1]/F[m]*(b-a), e(a + F[m-1]/F[m]*(b-a))
        history.append({"kind": "iteration", "iteration": len(history)+1,
                        "fib_index": m+1, "a_before": old[0], "b_before": old[1],
                        "c": old[2], "d": old[3], "fc": old[4], "fd": old[5],
                        "decision": decision, "a_after": a, "b_after": b,
                        "last_step": False})
    old = (a, b, c, d, fc, fd)
    if fc <= fd:
        b, d, fd, decision = d, c, fc, "left"
    else:
        a, c, fc, decision = c, d, fd, "right"
    history.append({"kind": "iteration", "iteration": len(history)+1,
                    "fib_index": 4, "a_before": old[0], "b_before": old[1],
                    "c": old[2], "d": old[3], "fc": old[4], "fd": old[5],
                    "decision": decision, "a_after": a, "b_after": b,
                    "last_step": False})
    eta0 = eps/10 if eps is not None else (b-a)*1e-6
    eta = max(8*math.ulp(max(abs(a), abs(b), 1)), min(eta0, (b-a)*1e-3))
    if decision == "left":
        c = d - eta
        if not a < c < d:
            c = math.nextafter(d, a)
        fc = e(c)
    else:
        d = c + eta
        if not c < d < b:
            d = math.nextafter(c, b)
        fd = e(d)
    old_a, old_b = a, b
    if fc <= fd:
        b, last_decision = d, "left"
    else:
        a, last_decision = c, "right"
    history.append({"kind": "iteration", "iteration": len(history)+1,
                    "fib_index": 3, "a_before": old_a, "b_before": old_b,
                    "c": c, "d": d, "fc": fc, "fd": fd,
                    "decision": last_decision, "a_after": a, "b_after": b,
                    "last_step": True, "last_step_eta": eta})
    reason = "accuracy" if eps is not None and b-a <= 2*eps else "budget"
    return _finish("fibonacci", e, a, b, history, reason, {"fibonacci_index": n})


def _parabola_vertex(points):
    """Вершина интерполяционной параболы через три точки (без производных)."""
    (x1, y1), (x2, y2), (x3, y3) = points
    d1, d2, d3 = (x1-x2)*(x1-x3), (x2-x1)*(x2-x3), (x3-x1)*(x3-x2)
    if not d1*d2*d3:
        return None
    A = y1/d1 + y2/d2 + y3/d3
    B = -y1*(x2+x3)/d1 - y2*(x1+x3)/d2 - y3*(x1+x2)/d3
    return -B/(2*A) if math.isfinite(A) and math.isfinite(B) and A > 0 else None


def brent_search(f, a, b, *, eps):
    """Метод Брента: параболическая интерполяция с защитой золотым сечением."""
    a, b, e, fa, fb = _start(f, a, b, eps, None)
    x, fx, w, fw, v, fv = (a+b)/2, None, a, fa, b, fb
    fx = e(x)
    golden, step, history = (3-math.sqrt(5))/2, b-a, []
    while b-a > 2*eps:
        old_a, old_b, old_x, old_fx = a, b, x, fx
        tol, mid = max(eps*.05, 8*math.ulp(max(abs(x), 1))), (a+b)/2
        vertex = _parabola_vertex([(x, fx), (w, fw), (v, fv)]) if len({x,w,v}) == 3 else None
        kind, accepted = "golden", False
        u = vertex
        if u is not None and a+tol < u < b-tol and u not in {x,w,v} and not e.has(u):
            accepted = abs(u-x) < min(.5*abs(step), .5*(b-a)) and abs(u-x) > tol
        if not accepted:
            u = x + golden*(b-x) if x < mid else x - golden*(x-a)
            if u in {x,w,v} or e.has(u):
                u = x + (1 if x < mid else -1)*max(2*tol, 16*math.ulp(x or 1))
            if not a < u < b or u in {x,w,v} or e.has(u):
                u = mid
            if u in {x,w,v} or e.has(u):
                reason = "rounding"
                break
        else:
            kind = "parabolic"
        fu = e(u)
        if fu < fx:
            if u < x: b = x
            else: a = x
            v, fv, w, fw, x, fx = w, fw, x, fx, u, fu
        else:
            if u < x: a = u
            else: b = u
            if fu < fw or w == x:
                v, fv, w, fw = w, fw, u, fu
            elif fu < fv or v == x or v == w:
                v, fv = u, fu
        step = u-old_x
        history.append({"kind": "iteration", "iteration": len(history)+1,
                        "a_before": old_a, "b_before": old_b,
                        "x_before": old_x, "fx_before": old_fx,
                        "candidate": u, "fcandidate": fu, "step_type": kind,
                        "parabolic_vertex": vertex, "parabolic_accepted": accepted,
                        "a_after": a, "b_after": b, "x_after": x, "fx_after": fx})
    else:
        reason = "accuracy"
    return _finish("brent", e, a, b, history, reason, {
        "parabolic_steps": sum(h.get("step_type") == "parabolic" for h in history),
        "golden_steps": sum(h.get("step_type") == "golden" for h in history)})


def make_functions(c=.37, r=.4):
    return {"f1": lambda x: x, "f2": lambda x: -x,
            "f3": lambda x: (x-c)**2, "f4": lambda x: abs(x-c),
            "f5": lambda x: (x-c)**4,
            "f6": lambda x: max(abs(x-c)-r, 0.)}


def minimum_data(name, x, c=.37, r=.4):
    if name == "f1": return -2., abs(x+2), x+2
    if name == "f2": return -2., abs(x-2), 2-x
    if name == "f3": return 0., abs(x-c), (x-c)**2
    if name == "f4": return 0., abs(x-c), abs(x-c)
    if name == "f5": return 0., abs(x-c), (x-c)**4
    if name == "f6": return 0., max(c-r-x, x-c-r, 0.), max(abs(x-c)-r, 0.)
    raise KeyError(name)


def g_nonunimodal(x):
    return min((x-1.2)**2, (x+.8)**2+.15)
