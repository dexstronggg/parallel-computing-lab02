# Лабораторная работа № 2

## Коллективные операции MPI. Скалярное произведение и умножение транспонированной матрицы на вектор

[Отчёт о выполнении лабораторной работы](report.md)

| Параметр | Значение |
|---|---|
| Дисциплина | Параллельные вычисления |
| Студент | Юрьев Илья |
| Группа | ПИН-м-о-26-1 |

## Структура проекта

| Путь | Содержимое |
|---|---|
| [src](src) | Реализации MPI и командная строка для двух задач |
| [data](data) | Контрольная прямоугольная матрица и вектор |
| [scripts](scripts) | Проверка корректности, повторение измерений и построение графика |
| [report](report) | Исходные серии, сводная таблица и график |
| [report.md](report.md) | Алгоритмы, ручной пример, результаты и выводы |

## Подготовка

Измерения выполнены на Windows 11 с Python 3.12.4 (64 бита) и Intel MPI. Выполните в PowerShell из корня этой лабораторной:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:Path = "$PWD\.venv\Scripts;$PWD\.venv\Library\bin;$env:Path"
mpiexec -n 2 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.rank, MPI.get_vendor())"
```

Пакет `impi-rt` устанавливает Intel MPI вместе с `mpiexec.exe` в каталог `.venv\Library\bin`. При проверке оба ранга должны вывести `Intel MPI`. В новом окне PowerShell перейдите в каталог лабораторной и повторите строку с `$env:Path` для уже созданного окружения.

## Контрольный запуск

```text
mpiexec -n 4 python -m src.lab dot --size 5 --mode reduce
mpiexec -n 4 python -m src.lab dot --size 5 --mode allreduce
mpiexec -n 4 python -m src.lab atx --data data --output Results_atx.dat
mpiexec -n 4 python -m scripts.check
```

Первые две команды выводят сумму квадратов от 1 до 5, равную 55. В режиме `allreduce` значение проверяется на каждом ранге, печатает его ранг 0. Третья команда записывает три компоненты вектора в `Results_atx.dat`. Их ожидаемые значения по порядку — `-3.5`, `-9`, `6`.

## Воспроизведение эксперимента

```text
python scripts/benchmark.py
```

Скрипт запускает обе задачи на 1, 2 и 4 процессах и обновляет [исходные измерения](report/measurements.csv), [сводную таблицу](report/summary.csv) и [график](report/timings.png). Параметры генерации зафиксированы в [измерителе](scripts/measure.py). Для GitHub подготовлена [проверка стиля и корректности на Open MPI](.github/workflows/check.yml).
