import numpy as np

# ============================================================
# РАСЧЁТЫ
# ============================================================

def task1_saati(A):
    print("=" * 50)
    print("МЕТОД СААТИ")
    print("=" * 50)
    n = A.shape[0]
    
    # 1. Средние геометрические (цены)
    geo = np.prod(A, axis=1) ** (1/n)
    print(f"Средние геометрические (цены): {np.round(geo, 4)}")
    
    # 2. Сумма цен
    sum_geo = np.sum(geo)
    print(f"Сумма цен: {sum_geo:.4f}")
    
    # 3. Веса
    weights = geo / sum_geo
    print(f"Веса: {np.round(weights, 4)}")
    
    # Ранжирование
    order = np.argsort(-weights) + 1
    print(f"Ранжирование (лучшая первая): {order}")
    
    # Проверка на непротиворечивость
    col_sums = np.sum(A, axis=0)
    print(f"Суммы столбцов: {np.round(col_sums, 4)}")
    
    lambda_max = np.sum(col_sums * weights)
    print(f"λ_max (лямбда макс): {lambda_max:.4f}")
    
    IS = (lambda_max - n) / (n - 1)
    print(f"Индекс согласованности ИС: {IS:.4f}")
    
    SLS = {3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
    sls = SLS[n]
    print(f"Случайная согласованность СлС: {sls}")
    
    OS = IS / sls
    print(f"Отношение согласованности ОС: {OS:.4f}")
    print(f"Вывод: {'Согласованность приемлема (ОС ≤ 0.2)' if OS <= 0.2 else 'ПРОТИВОРЕЧИВОСТЬ! Нужно уточнить матрицу'}")
    print()
    return weights

def task2_preferences(ranking):
    print("=" * 50)
    print("МЕТОД ПРЕДПОЧТЕНИЙ")
    print("=" * 50)
    M, N = ranking.shape
    
    # Преобразование: x' = N - x
    transformed = N - ranking
    print(f"Преобразованная матрица:\n{transformed}")
    
    # Суммы по альтернативам
    sums = np.sum(transformed, axis=0)
    print(f"Суммы оценок по альтернативам: {sums}")
    
    total = np.sum(sums)
    print(f"Общая сумма: {total}")
    
    weights = sums / total
    print(f"Веса: {np.round(weights, 4)}")
    
    order = np.argsort(-weights) + 1
    print(f"Ранжирование: {order}")
    
    # Проверка согласованности (коэффициент конкордации)
    rank_sums = np.sum(ranking, axis=0)  # суммы рангов
    
    A = M * (N + 1) / 2
    print(f"A = M(N+1)/2 = {A:.1f}")
    
    S = np.sum((rank_sums - A) ** 2)
    print(f"S = {S:.1f}")
    
    W = 12 * S / (M**2 * (N**3 - N))
    print(f"Коэффициент конкордации W: {W:.4f}")
    print(f"Вывод: {'Согласованность достаточна (W > 0.5)' if W > 0.5 else 'НЕСОГЛАСОВАННОСТЬ! Требуется анализ'}")
    
    # Анализ расхождений: какие альтернативы вызывают споры
    print("\nАнализ разногласий по альтернативам (стандартное отклонение рангов):")
    std_alternatives = np.std(ranking, axis=0, ddof=1)
    for i, std in enumerate(std_alternatives, 1):
        print(f"  А{i}: σ = {std:.2f} {'← сильные разногласия' if std > 1.0 else ''}")
    print()
    return weights

def task3_rank_method(scores):
    print("=" * 50)
    print("МЕТОД РАНГА")
    print("=" * 50)
    M, N = scores.shape
    
    sums = np.sum(scores, axis=0)
    print(f"Суммы баллов: {sums}")
    
    total = np.sum(sums)
    weights = sums / total
    print(f"Веса: {np.round(weights, 4)}")
    
    order = np.argsort(-weights) + 1
    print(f"Ранжирование: {order}")
    
    # Проверка согласованности
    means = np.mean(scores, axis=0)
    print(f"Средние оценки: {np.round(means, 2)}")
    
    # Дисперсии экспертов (отклонение от средних по альтернативам)
    print("\nДисперсии категорий (чем больше, тем сильнее эксперт отличается от других):")
    for i in range(M):
        var_exp = np.sum((scores[i] - means) ** 2) / (N - 1)
        print(f"  Категория {i+1}: {var_exp:.2f} {'← сильно отличается' if var_exp > 10 else ''}")
    
    print("\nДисперсии альтернатив (чем больше, тем больше споров об альтернативе):")
    for j in range(N):
        var_alt = np.var(scores[:, j], ddof=1)
        print(f"  Телефон ({j+1}): {var_alt:.2f} {'← сильные разногласия' if var_alt > 5 else ''}")
    print()
    return weights


krit = np.array([
    [1,     3,    1,   1/2,  5],
    [1/3,   1,   1/4,  1/7,  2],
    [1,     4,    1,    1,   6],
    [2,     7,    1,    1,   8],
    [1/5,  1/2,  1/6,  1/8,  1] 
])

price = np.array([
    [1,    4,   1/2],
    [1/4,  1,   1/5],
    [2,    5,    1 ] 
])


size = np.array([
    [ 1,   1/2,    3 ],
    [ 2,    1,     4 ],
    [1/3,  1/4,    1 ] 
])


rooms = np.array([
    [1,    1,   2],
    [1,    1,   3],
    [1/2, 1/3,  1] 
])


dist = np.array([
    [1,    1/3,  4],
    [3,     1,   5],
    [1/4,  1/5,  1] 
])


cat = np.array([
    [1,    2,   1/5],
    [1/2,  1,   1/6],
    [5,    6,    1 ] 
])

w_krit = task1_saati(krit)
w_price= task1_saati(price)
w_size = task1_saati(size)
w_rooms= task1_saati(rooms)
w_dist = task1_saati(dist)
w_cat  = task1_saati(cat)

W = np.column_stack([w_price, w_size, w_rooms, w_dist, w_cat])

final = W @ w_krit

print("Итоговые веса: ", final)
print("Лучшая квартира: ", np.argmax(final) + 1)


# ============================================================
# ЛАБОРАТОРНАЯ РАБОТА № 6
# ============================================================

print("\n" + "=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА № 6")
print("=" * 60)

ranking_6 = np.array([
    [2, 3, 1, 4],
    [3, 2, 1, 4],
    [1, 3, 2, 4],
    [2, 3, 1, 4],
    [2, 3, 1, 4],
    [3, 2, 1, 4]
])

w_pref_6 = task2_preferences(ranking_6)

print("Итоговые веса поставщиков:")
suppliers = ["Посредник 1", "Посредник 2", "Изготовитель", "Посредник 3"]
print("По методу предпочтений:")
for i, (name, w) in enumerate(zip(suppliers, w_pref_6), 1):
    print(f"  {name}: {w:.4f} ({w*100:.1f}%)")


# ============================================================
# ЛАБОРАТОРНАЯ РАБОТА № 7
# ============================================================

print("\n" + "=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА № 7")
print("=" * 60)

scores_7 = np.array([
    [5, 8, 9, 7], # цена
    [8, 9, 9, 9], # камера
    [8, 9, 7, 6], # автономность
    [9, 7, 8, 5], # производительность
    [8, 9, 7, 6]  # вес
])

w_rank_7 = task3_rank_method(scores_7)

print("Итоговые веса альтернатив:")
phones = ["iPhone 16", "Samsung Galaxy S24", "Xiaomi 14", "Google Pixel 8"]
print("По методу ранга:")
for i, (name, w) in enumerate(zip(phones, w_rank_7), 1):
    print(f"  {name}: {w:.4f} ({w*100:.1f}%)")