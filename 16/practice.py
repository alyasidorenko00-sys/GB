# Практический билет № 16
# Файл data.csv должен находиться рядом с practice.py.
# Запуск: python practice.py

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

FILE = "data.csv"
THRESHOLD = 50
NEW_STUDENT = [72, 13, 14]

# 1. ПОДГОТОВКА ДАННЫХ
print("\n" + "=" * 60)
print("ЗАДАНИЕ 1. ПОДГОТОВКА ДАННЫХ")
df = pd.read_csv(FILE)

print("\nПервые пять строк:")
print(df.head())
print("\nТипы столбцов:")
print(df.dtypes)
print("\nКоличество пропусков по столбцам:")
print(df.isna().sum())
print("\nКоличество полных повторов до удаления:", df.duplicated().sum())

df = df.drop_duplicates().copy()
homework_mean = df["homework"].mean()
df["homework"] = df["homework"].fillna(homework_mean)

print("\nПосле удаления повторов и заполнения homework:")
print("Количество строк:", len(df))
print("Количество повторов:", df.duplicated().sum())
print("Количество пропусков по столбцам:")
print(df.isna().sum())
print("Среднее, которым заполнены пропуски homework:", round(homework_mean, 2))

# 2. АНАЛИЗ ДАННЫХ
print("\n" + "=" * 60)
print("ЗАДАНИЕ 2. АНАЛИЗ ДАННЫХ")
mean_attendance = df["attendance"].mean()
max_hours = df["study_hours"].max()
passed_count = int((df["passed"] == 1).sum())
passed_percent = passed_count / len(df) * 100

low_attendance_ids = df.loc[df["attendance"] < THRESHOLD, "student_id"].tolist()

print("Средняя посещаемость:", round(mean_attendance, 2), "%")
print("Максимум часов подготовки:", max_hours)
print("Количество сдавших:", passed_count)
print("Процент сдавших:", round(passed_percent, 2), "%")
print(f"ID студентов с посещаемостью строго ниже {THRESHOLD}%:")
print(low_attendance_ids)
print("Количество таких студентов:", len(low_attendance_ids))
print("Вывод: этим студентам стоит предложить консультацию, так как низкая посещаемость "
      "может означать, что они пропустили важные темы. Консультация поможет выявить "
      "пробелы и составить план дополнительной подготовки.")

# 3. ВИЗУАЛИЗАЦИЯ
print("\n" + "=" * 60)
print("ЗАДАНИЕ 3. ВИЗУАЛИЗАЦИЯ")

plt.figure(figsize=(8, 5))
hist_counts, hist_edges = np.histogram(df["attendance"], bins=10)
plt.hist(df["attendance"], bins=10, edgecolor="black")
plt.title("Распределение посещаемости студентов")
plt.xlabel("Посещаемость, %")
plt.ylabel("Количество студентов")
plt.tight_layout()
plt.savefig("01_attendance_hist.png", dpi=150)
plt.close()

top_bin = int(np.argmax(hist_counts))
print("Вывод по гистограмме: больше всего студентов в диапазоне "
      f"от {hist_edges[top_bin]:.1f}% до {hist_edges[top_bin + 1]:.1f}% "
      f"(количество: {hist_counts[top_bin]}).")

result_counts = df["passed"].value_counts().reindex([1, 0], fill_value=0)
plt.figure(figsize=(7, 5))
plt.bar(["Сдали", "Не сдали"], [result_counts[1], result_counts[0]], edgecolor="black")
plt.title("Результаты экзамена")
plt.xlabel("Результат экзамена")
plt.ylabel("Количество студентов")
plt.tight_layout()
plt.savefig("02_exam_results.png", dpi=150)
plt.close()

print("Вывод по столбчатой диаграмме: сдали "
      f"{result_counts[1]} студентов, не сдали {result_counts[0]}.")

# 4. КЛАСТЕРИЗАЦИЯ И КЛАССИФИКАЦИЯ
print("\n" + "=" * 60)
print("ЗАДАНИЕ 4. КЛАСТЕРИЗАЦИЯ И КЛАССИФИКАЦИЯ")

group_data = df[["attendance", "study_hours"]].copy()
cluster_scaler = StandardScaler()
scaled_groups = cluster_scaler.fit_transform(group_data)

kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
group_data["cluster"] = kmeans.fit_predict(scaled_groups)

cluster_sizes = group_data["cluster"].value_counts().sort_index()
cluster_means = group_data.groupby("cluster")["attendance"].mean()

print("Размеры кластеров:")
print(cluster_sizes)
print("\nСредняя посещаемость в каждом кластере:")
print(cluster_means.round(2))
lowest_cluster = int(cluster_means.idxmin())
print(f"Кластер с самой низкой средней посещаемостью: {lowest_cluster} "
      f"(средняя посещаемость {cluster_means.loc[lowest_cluster]:.2f}%).")

# Для задания 5 готовим обучающую и тестовую выборки.
# Среднее для пропусков вычисляется только по обучающей части.
source = pd.read_csv(FILE).drop_duplicates().copy()
features = ["attendance", "homework", "study_hours"]
X = source[features]
y = source["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

imputer = SimpleImputer(strategy="mean")
scaler = StandardScaler()
X_train_ready = imputer.fit_transform(X_train)
X_test_ready = imputer.transform(X_test)
train = scaler.fit_transform(X_train_ready)
test = scaler.transform(X_test_ready)

tree3 = DecisionTreeClassifier(max_depth=3, random_state=42)
tree3.fit(train, y_train)
print("\nДерево решений глубины 3 обучено для прогноза passed.")

# 5. ПРОГНОЗИРОВАНИЕ
print("\n" + "=" * 60)
print("ЗАДАНИЕ 5. ПРОГНОЗИРОВАНИЕ")

tree5 = DecisionTreeClassifier(max_depth=5, random_state=42)
tree5.fit(train, y_train)

lr = LogisticRegression(max_iter=1000)
lr.fit(train, y_train)

models = {"tree3": tree3, "tree5": tree5, "lr": lr}
scores = {}

print("Accuracy моделей:")
for name, model in models.items():
    prediction = model.predict(test)
    scores[name] = accuracy_score(y_test, prediction)
    print(f"{name}: {scores[name]:.3f}")

best_name = max(scores, key=scores.get)
best_model = models[best_name]

student = pd.DataFrame([NEW_STUDENT], columns=features)
student_ready = imputer.transform(student)
student_scaled = scaler.transform(student_ready)
prediction = int(best_model.predict(student_scaled)[0])

print("\nДанные нового студента:")
print(f"Посещаемость: {NEW_STUDENT[0]}%, выполнено работ: {NEW_STUDENT[1]}, "
      f"подготовка: {NEW_STUDENT[2]} ч.")
print("Лучшая модель:", best_name)
print("Прогноз:", prediction, "(1 — сдаст, 0 — не сдаст)")
print(f"Accuracy лучшей модели: {scores[best_name]:.3f}")

if scores[best_name] >= 0.75:
    print("Ориентир Accuracy >= 0.75: достигнут.")
else:
    print("Ориентир Accuracy >= 0.75: НЕ достигнут. Поэтому прогноз следует "
          "считать ориентировочным, а не гарантированным.")

if prediction == 1:
    print("Рекомендация: прогноз положительный. Продолжать подготовку и поддерживать "
          "посещаемость; результат модели не гарантирует сдачу.")
else:
    print("Рекомендация: прогноз отрицательный. Предложить консультацию и дополнительную "
          "подготовку, уделив внимание посещаемости и выполнению работ.")

print("\nГрафики сохранены в файлах 01_attendance_hist.png и 02_exam_results.png.")
