# Gait Tracker

Prosty skrypt wykorzystujący MediaPipe Pose do monitorowania kątów biodra, kolana i kostki w czasie rzeczywistym. Program porównuje wartości z referencyjnymi zakresami faz chodu i informuje, czy użytkownik mieści się w tolerancji.

## Wymagania

- Python 3.9+
- Kamera internetowa
- Zainstalowane pakiety: `mediapipe`, `opencv-python`, `numpy`

Instalacja zależności:

```bash
pip install mediapipe opencv-python numpy
```

## Uruchomienie

```bash
python gait_tracker.py
```

Przydatne argumenty:

- `--side LEFT|RIGHT` – wybór monitorowanej strony ciała (domyślnie lewa)
- `--hip-phase`, `--knee-phase`, `--ankle-phase` – nazwy faz chodu zdefiniowane w kodzie (np. `initial_contact`, `mid_stance`, `pre_swing`)
- `--camera-index N` lub `--video plik.mp4` – wybór źródła (kamera lub nagranie)
- `--resolution WxH` – wymuszenie rozdzielczości, np. `1280x720`
- `--tolerance-hip|knee|ankle` – tolerancja (°) osobno dla stawów (domyślnie 10°)
- `--smooth-alpha` – wygładzanie EMA kątów (0 wyłącza, domyślnie 0.2)
- `--log ścieżka.csv` – zapis kątów (timestamp, hip, knee, ankle) do pliku CSV

Wyjście programu to okno OpenCV z podglądem kamery. Zielone napisy oznaczają wartości w zakresie, czerwone informują o przekroczeniu z komentarzem w panelu.

Zamknięcie programu następuje po wciśnięciu klawisza `q`.

