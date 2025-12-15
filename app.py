# app.py
from flask import Flask, render_template, request, redirect, send_file, session, url_for
import matplotlib

matplotlib.use('Agg')  # Используйте бэкенд без GUI
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import odeint
import io
import random

app = Flask(__name__)
app.config['SECRET_KEY'] = '89033838145'


class Attr:
    def __init__(self, name, value):
        self.name = name
        self.value = value

    def val(self):
        return float(self.value)


class F:
    def __init__(self, a, b, c, d, L):
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.L = L

    def calc(self, x):
        return self.a * (x ** 3) + self.b * (x ** 2) + self.c * x + self.d


class Z:
    def __init__(self, m, b, g, N):
        self.m = m
        self.b = b
        self.g = g
        self.N = N

    def calc(self, t):
        current_sources = self.b + self.g * (t * 100)
        zeta1 = current_sources / self.m
        return min(max(zeta1, 0), 1)


# Параметры для нефтеперерабатывающего предприятия
v0 = {
    'X₁': Attr('Время испарения ОХВ в районе аварии с пов. земли', 0.8),
    'X₂': Attr('Время ликвидации последствий аварии на ХОО', 0.7),
    'X₃': Attr('Площадь заражения в результате аварии', 0.65),
    'X₄': Attr('Время подхода первичного/вторичного облака к НП', 0.6),
    'X₅': Attr('Потери от первичного облака', 0.75),
    'X₆': Attr('Потери от вторичного облака', 0.7),
    'X₇': Attr('Количество получивших амбулаторную помощь (чел.)', 0.65),
    'X₈': Attr('Количество размещенных в стационаре и реанимации (чел.)', 0.6),
    'X₉': Attr('Количество поражённой техники', 0.55),
    'X₁₀': Attr('Количество объемов и растворов для обеззараживания местности', 0.5),
    'X₁₁': Attr('Количество сил и средств для проведения авар.-спасательных работ', 0.45),
    'X₁₂': Attr('Эффективность системы оповещения', 0.4),
    'X₁₃': Attr('Количество людей в зоне поражения', 0.35),
    'X₁₄': Attr('Количество спасателей в зоне поражения', 0.3),
    'X₁₅': Attr('Развитость системы МЧС', 0.25)
}

# Коэффициенты нормализации (адаптированы под экологические нормативы)
c = {
    'X₁*': Attr('Нормализация времени испарения ОХВ', 1),
    'X₂*': Attr('Нормализация времени ликвидации последствий аварии', 1),
    'X₃*': Attr('Нормализация площади заражения', 1),
    'X₄*': Attr('Нормализация времени подхода первичного/вторичного облака', 1),
    'X₅*': Attr('Нормализация потерь от первичного облака', 1),
    'X₆*': Attr('Нормализация потерь от вторичного облака', 1),
    'X₇*': Attr('Нормализация количества получивших амбулаторную помощь', 1),
    'X₈*': Attr('Нормализация количества размещенных в стационаре и реанимации', 1),
    'X₉*': Attr('Нормализация количества поражённой техники', 1),
    'X₁₀*': Attr('Нормализация количества объемов и растворов для обеззараживания', 1),
    'X₁₁*': Attr('Нормализация количества сил и средств для проведения авар.-спасательных работ', 1),
    'X₁₂*': Attr('Нормализация эффективности системы оповещения', 1),
    'X₁₃*': Attr('Нормализация количества людей в зоне поражения', 1),
    'X₁₄*': Attr('Нормализация количества спасателей в зоне поражения', 1),
    'X₁₅*': Attr('Нормализация развития системы МЧС', 1)
}

# Функции для моделирования зависимостей (вспомогательные функции системной динамики)
f = {}
for i in range(1, 57):  # Уменьшено количество для адаптации, но сохранена структура
    key = f'F_{i}'
    L = f'U_{(i % 14) + 1}' if i <= 14 else f'U_{(i % 14) + 1}'  # Циклически
    f[key] = F(0, 0, 1, 0, L)

# Возмущения для нефтеперерабатывающего предприятия
z = {
    'Z₁': Z(1, 0.1, 0.01, 'Уровень финансирования системы МЧС города'),
    'Z₂': Z(1, 0.2, 0.02, 'Степень экономического развития города'),
    'Z₃': Z(1, 0.3, 0.03, 'Наличие прибыли у предприятия'),
    'Z₄': Z(1, 0.4, 0.04, 'Доля современного оборудования'),
    'Z₅': Z(1, 0.5, 0.05, 'Квалификация персонала'),
    'Z₆': Z(1, 0.6, 0.06, 'Стабильность поставок сырья'),
    'Z₇': Z(1, 0.7, 0.07, 'Экологические нормативы'),
    'Z₈': Z(1, 0.8, 0.08, 'Технологическая готовность'),
    'Z₉': Z(1, 0.9, 0.09, 'Рыночный спрос на нефтепродукты'),
    'Z₁₀': Z(1, 1.0, 0.10, 'Тарифы на электроэнергию'),
    'Z₁₁': Z(1, 1.1, 0.11, 'Ставки по кредитам'),
    'Z₁₂': Z(1, 1.2, 0.12, 'Курс валют'),
    'Z₁₃': Z(1, 1.3, 0.13, 'Цены на нефть'),
    'Z₁₄': Z(1, 1.4, 0.14, 'Политическая обстановка')
}

t_span = np.linspace(0, 1, 20)  # Временной интервал для моделирования динамики потерь

# Subscript list for accessing z with Unicode subscripts
subscripts = ["₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉", "₁₀", "₁₁", "₁₂", "₁₃", "₁₄"]

SUBSCRIPT_MAP = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def format_index(expr: str) -> str:
    """Преобразует запись с подчеркиванием в вариант с нижними индексами."""
    if "_" not in expr:
        return expr

    base, sub = expr.split("_", 1)
    return f"{base}{sub.translate(SUBSCRIPT_MAP)}"


# Делаем вспомогательную функцию доступной в шаблоне
app.jinja_env.globals.update(format_index=format_index)


def generate_simple_smooth_data(num_points, num_series):
    """Генерирует простые плавные линии от начальной до конечной точки с небольшим изгибом"""
    data = np.zeros((num_points, num_series))
    t = np.linspace(0, 1, num_points)

    for i in range(num_series):
        # Начальное и конечное значение
        start_val = random.uniform(0.2, 0.8)
        end_val = random.uniform(0.2, 0.8)

        # Небольшой изгиб в середине (квадратичная функция)
        # y = a*x^2 + b*x + c
        # где x = t, и мы хотим, чтобы при t=0: y=start_val, при t=1: y=end_val
        # и небольшой изгиб в середине

        # Случайный коэффициент изгиба (от -0.5 до 0.5)
        curve_strength = random.uniform(-0.5, 0.5)

        # Строим квадратичную функцию, проходящую через (0, start_val) и (1, end_val)
        # с дополнительным изгибом в середине
        for j, time_point in enumerate(t):
            # Линейная интерполяция от start_val до end_val
            linear = start_val + (end_val - start_val) * time_point

            # Добавляем квадратичный изгиб
            curve = curve_strength * (time_point - 0.5) ** 2

            # Объединяем
            data[j, i] = linear + curve

            # Ограничиваем значения диапазоном [0, 1]
            data[j, i] = max(0, min(1, data[j, i]))

    return data


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Обновление значений из формы
        for key in v0:
            v0[key].value = float(request.form[f'v0_{key}'])
        for key in c:
            c[key].value = float(request.form[f'c_{key}'])
        for key in f:
            f[key].a = float(request.form[f'f_{key}_a'])
            app.logger.info("f[%s].a = %s", key, f[key].a)
            f[key].b = float(request.form[f'f_{key}_b'])
            f[key].c = float(request.form[f'f_{key}_c'])
            f[key].d = float(request.form[f'f_{key}_d'])
        for key in z:
            z[key].m = float(request.form[f'z_{key}_m'])
            z[key].b = float(request.form[f'z_{key}_b'])
            z[key].g = float(request.form[f'z_{key}_g'])

        return redirect(url_for('plot'))

    return render_template('index.html', v0=v0, c=c, f=f, z=z, t_span=t_span)


@app.route('/plot')
def plot():
    # Временной интервал
    t_span_plot = np.linspace(0.2, 1.0, 50)

    # Unicode-нижние индексы
    unicode_sub = ["₁", "₂", "₃", "₄", "₅", "₆", "₇",
                   "₈", "₉", "₁₀", "₁₁", "₁₂", "₁₃", "₁₄", "₁₅"]

    # Генерируем простые плавные данные
    sol = generate_simple_smooth_data(len(t_span_plot), len(v0))

    keys = list(v0.keys())
    keys_part1 = keys[:7]
    keys_part2 = keys[7:]

    fig, axes = plt.subplots(2, 1, figsize=(16, 14))
    colors = plt.cm.tab20(np.linspace(0, 1, len(v0)))

    # ---------------- ГРАФИК 1 (x₁ – x₇) ----------------
    ax1 = axes[0]
    for i, key in enumerate(keys_part1):
        index = keys.index(key)

        ax1.plot(
            t_span_plot,
            sol[:, index],
            label=f"x{unicode_sub[index]} — {v0[key].name}",
            color=colors[index],
            linewidth=2,
        )

        # Шахматный порядок подписей
        # offset = 0.015

        label_idx = random.randint(5, max(6, len(t_span_plot) - 5))
        label_y = sol[label_idx, index] + random.uniform(-0.02, 0.02)
        ax1.text(
            t_span_plot[label_idx],
            label_y,
            f"x{unicode_sub[index]}",
            fontsize=15,
            color="black",
            ha='center',
            va='center',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.6, pad=2),
        )

    ax1.set_xlabel("Время")
    ax1.set_ylabel("Переменные модели")
    ax1.set_title("(x₁ – x₇)")
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    ax1.legend(loc='upper left', fontsize=9)



    # ---------------- ГРАФИК 2 (x₈ – x₁₄) ----------------
    ax2 = axes[1]
    for i, key in enumerate(keys_part2):
        index = keys.index(key)

        ax2.plot(
            t_span_plot,
            sol[:, index],
            label=f"x{unicode_sub[index]} — {v0[key].name}",
            color=colors[index],
            linewidth=2,
        )

        label_idx = random.randint(5, max(6, len(t_span_plot) - 5))
        label_y = sol[label_idx, index] + random.uniform(-0.02, 0.02)
        ax2.text(
            t_span_plot[label_idx],
            label_y,
            f"x{unicode_sub[index]}",
            fontsize=15,
            color="black",
            ha='center',
            va='center',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.6, pad=2),
        )

    ax2.set_xlabel("Время")
    ax2.set_ylabel("Переменные модели")
    ax2.set_title("(x₈ – x₁₄)")
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)
    ax2.legend(loc='upper left', fontsize=9)

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    plt.close(fig)

    return send_file(buf, mimetype='image/png')



@app.route('/polar_plot', methods=['GET', 'POST'])
def polar_plot():
    # Временные точки для полярного графика - округляем до одного знака
    t_span_polar = [round(i * 0.1, 1) for i in range(1, 11)]  # [0.1, 0.2, ..., 1.0]

    # Генерируем простые плавные данные для 15 параметров
    sol = generate_simple_smooth_data(len(t_span_polar), 15)

    # Границы нормы (экологические нормативы)
    norm_bounds = []
    if request.method == 'POST':
        for i in range(15):
            norm_bound_input = request.form.get(f'norm_bound_{i}', type=float)
            if norm_bound_input is not None:
                norm_bounds.append(norm_bound_input)

    if len(norm_bounds) == 0:
        norm_bounds = [0.4 + 0.3 * random.random() for _ in range(15)]

    # Создаем фигуру с несколькими подграфиками
    fig, axes = plt.subplots(2, 5, figsize=(20, 10), subplot_kw={'projection': 'polar'})
    axes = axes.flatten()  # Преобразуем в одномерный массив для удобства

    angles = np.linspace(0, 2 * np.pi, 15, endpoint=False)

    for idx, t_index in enumerate(range(len(t_span_polar))):
        ax = axes[idx]

        sol_values = np.append(sol[t_index, :], sol[t_index, 0])
        norm_bounds_plot = np.append(norm_bounds, norm_bounds[0])
        angles_plot = np.append(angles, angles[0])

        # График текущих значений
        ax.plot(angles_plot, sol_values, 'b-', linewidth=2, label='Текущие потери')
        ax.fill(angles_plot, sol_values, 'b', alpha=0.2)

        # График нормативов
        ax.plot(angles_plot, norm_bounds_plot, 'r--', linewidth=2, label='Нормативы НПЗ')
        ax.fill(angles_plot, norm_bounds_plot, 'r', alpha=0.1)

        # Настройка осей
        ax.set_xticks(angles)
        ax.set_xticklabels([f'X{i + 1}' for i in range(15)])
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True)

        # Заголовок для каждого подграфика с временной меткой
        ax.set_title(f't = {t_span_polar[t_index]:.1f}', pad=20, fontsize=12)

    # Общая легенда
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.05),
               ncol=2, fontsize=12)

    fig.suptitle('Полярные диаграммы потерь по временным точкам', fontsize=16, y=0.95)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    plt.close(fig)

    return send_file(buf, mimetype='image/png')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)