# Face & Hand Tracker

Проследяване на лица и до 4 ръце в реално време с Python, OpenCV и MediaPipe Tasks API — с адаптивна EMA, 21-точков скелет, броене на пръсти, разпознаване на жестове и скала за `Pinch`.

## Инсталация
```bash
pip install -r requirements.txt
```
*(Ако нямаш `requirements.txt`: `pip install opencv-python mediapipe numpy`)*

Изтегли моделите в папка `models/`:
- `blaze_face_short_range.tflite` (MediaPipe Face Detector)
- `hand_landmarker.task` (MediaPipe Hand Landmarker)

## Стартиране
```bash
python -m src.main
```

## Цветово кодиране
- **Зелено** — лица
- **Циан** — лява ръка (рамка и скелет)
- **Оранжево** — дясна ръка (рамка и скелет)
- **Магента** — активен жест `Pinch` (рамка, точка и скала)

## Разпознати жестове
`Open Palm`, `Fist`, `Thumbs Up`, `Thumbs Down`, `Victory` (само нагоре), `Pointing`, `Pinch`

## Клавишни контроли
- `f` — включване/изключване на лица
- `h` — включване/изключване на ръце
- `l` — включване/изключване на 21-точковия скелет
- `g` — включване/изключване на жестове
- `p` — включване/изключване на скалата за `Pinch`
- `s` — включване/изключване на адаптивната EMA
- `q` или `Esc` — изход
- `a` — включване/изключване на Auto Capture (задържане на `Victory` за 1.5s)
- `c` — незабавна снимка в папка `captures/`
- `d` — включване/изключване на Air Draw (рисуване във въздуха)
- `m` — смяна на режима за рисуване (`Pointing` ↔ `Pinch`)
- `b` — смяна на цвета на четката
- `z` — връщане на последния щрих (`Undo`)
- `x` — изчистване на платното (`Clear`)


## Структура на проекта
- `src/camera.py` — видеопоток от камерата и FPS брояч
- `src/config.py` — централизирани настройки (frozen dataclasses)
- `src/detectors.py` — MediaPipe детектори за лица и ръце
- `src/tracker.py` — проследяване с ID номера и адаптивна EMA
- `src/gestures.py` — скелет, броене на пръсти, жестове и `Pinch` метър
- `src/main.py` — основен цикъл, визуализация и клавишни контроли
- `src/capture.py` — заснемане при жест, cooldown, светкавица и запис в `captures/`
- `src/air_draw.py` — рисуване във въздуха (Air Draw), цветове, Undo/Clear и курсор

