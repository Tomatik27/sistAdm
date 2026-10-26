import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

def solve_graphic(c, A, b, constraints_names, x1_lim, x2_lim, title):
    print("=" * 60)
    print(title)
    print("=" * 60)
    
    res = linprog(-np.array(c), A_ub=A, b_ub=b, bounds=(0, None), method='highs')
    x1_opt, x2_opt = res.x
    f_opt = -res.fun
    
    print(f"Оптимальная точка: x1 = {x1_opt:.4f}, x2 = {x2_opt:.4f}")
    print(f"Максимум целевой функции: f = {f_opt:.4f}")
    print()
    
    x1 = np.linspace(0, x1_lim, 400)
    plt.figure(figsize=(8, 6))
    
    for i, (row, bi, name) in enumerate(zip(A, b, constraints_names)):
        if row[1] != 0:
            line = (bi - row[0] * x1) / row[1]
            plt.plot(x1, line, label=f"{name}: {row[0]}x1 + {row[1]}x2 = {bi}")
            plt.fill_between(x1, 0, np.minimum(line, x2_lim), alpha=0.1)
        else:
            plt.axvline(bi / row[0], label=f"{name}: x1 = {bi/row[0]:.2f}")
    
    f_line = (f_opt - c[0] * x1) / c[1]
    plt.plot(x1, f_line, 'r--', linewidth=2, label=f"Целевая: f = {f_opt:.2f}")
    
    plt.plot(x1_opt, x2_opt, 'ro', markersize=10, label=f"Оптимум ({x1_opt:.2f}; {x2_opt:.2f})")
    
    plt.xlim(0, x1_lim)
    plt.ylim(0, x2_lim)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()
    
    return x1_opt, x2_opt, f_opt


# ============================================================
# ЗАДАЧА 1: Мороженое и сгущенное молоко
# max f = 5x1 + 2x2
# I:   4x1 + 3x2 <= 15   (сухое молоко)
# II: 15x1 + 8x2 <= 50   (цельное молоко)
# III: 3x1 +  x2 <= 9    (сахар)
# IV:        x2 <= 4     (спрос на сгущенку)
# x1, x2 >= 0
# ============================================================

c1 = [5, 2]
A1 = np.array([
    [4, 3],
    [15, 8],
    [3, 1],
    [0, 1]
])
b1 = [15, 50, 9, 4]
names1 = ["I (сухое молоко)", "II (цельное молоко)", "III (сахар)", "IV (спрос)"]

x1, x2, f = solve_graphic(c1, A1, b1, names1, 6, 8, "Задача 1: производство мороженого и сгущенки")


# ============================================================
# ЗАДАЧА 2: Столы и шкафы
# max f = 6x1 + 8x2
# I:  0.2x1 + 0.1x2 <= 40    (древесина 1 вида)
# II: 0.1x1 + 0.3x2 <= 60    (древесина 2 вида)
# III: 1.2x1 + 1.5x2 <= 371.4  (трудоемкость)
# x1, x2 >= 0
# ============================================================

c2 = [6, 8]
A2 = np.array([
    [0.2, 0.1],
    [0.1, 0.3],
    [1.2, 1.5]
])
b2 = [40, 60, 371.4]
names2 = ["I (древесина 1)", "II (древесина 2)", "III (трудоемкость)"]

x1, x2, f = solve_graphic(c2, A2, b2, names2, 250, 250, "Задача 2: производство столов и шкафов")
