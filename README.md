# Formula3D

Интерактивная 3D-визуализация математических формул на **Python + PyQt6 + OpenGL 4.1**.

## Возможности

- Параметрические поверхности и странные аттракторы
- Готовые формулы в каталоге и создание своей формулы через диалог
- Безопасный разбор уравнений через AST (без `eval`)
- Предпросмотр и отображение формул в LaTeX (Matplotlib MathText)
- 3D-сцена на OpenGL 4.1: шейдеры, освещение, палитры
- Вращение и масштабирование камеры мышью, ползунки параметров
- Экспорт текущего кадра в PNG

## Стек

- Python 3
- PyQt6 (`QMainWindow`, `QDialog`, `QOpenGLWidget`)
- OpenGL 4.1 Core
- NumPy
- Matplotlib (MathText / LaTeX)

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Сборка исполняемого файла

```bash
pip install pyinstaller
pyinstaller --noconfirm --clean --onefile --windowed --name Formula3D app.py
```

Готовый файл появится в `dist/Formula3D` (на Linux). Для Windows `.exe` сборка выполняется той же командой в Windows.

## Структура проекта

- `app.py` — главное окно и диалог своей формулы
- `renderer.py` — OpenGL-виджет и шейдеры
- `math_engine.py` — разбор формул, LaTeX и построение 3D-геометрии
- `formula_db.py` — каталог формул и палитры
- `requirements.txt` — зависимости
- `Formula3D.spec` — конфигурация PyInstaller
- `Formula3D_Presentation.pptx` / `.pdf` — презентация проекта
