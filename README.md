# Жести в текст

Прототип розпізнавання понять української жестової мови з камери телефона.

- `index.html`, `css`, `js` — інтерфейс;
- `js/detector.js` — MediaPipe PoseLandmarker і HandLandmarker;
- `js/features.js` — ознаки кадрів;
- `js/recognizer.js` — модель ONNX і запити до сервера онлайн-режиму;
- `model` — модель, словник і статистика нормалізації;
- `vendor` — MediaPipe Tasks і ONNX Runtime Web;
- `sw.js` — кеш для роботи без інтернету (генерує `build.py`).
