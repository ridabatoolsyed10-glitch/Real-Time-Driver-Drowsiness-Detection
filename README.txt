BLINKGUARD - Drowsy Driver Detection

Just run drowsy.py (press the Run / play button in VS Code, or type: python drowsy.py)

First run: it installs any missing library and trains the model by itself.
After that the app opens: Activate, Test Alarm, Settings, Quit.
Keys: 1 = Activate, 2 = Test Alarm, 3 = Settings, Q / Esc = back or quit.

Python 3.10 or 3.11 works best.

Extra commands (optional, for better results with your own data):
    python drowsy.py collect    record your own awake / drowsy data
    python drowsy.py train      train again
    python drowsy.py run        simple live window without the start page

NOTE: the demo CSV is synthetic data. Call it a "demo dataset" in your report.
