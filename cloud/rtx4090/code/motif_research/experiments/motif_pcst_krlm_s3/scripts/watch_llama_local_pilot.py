"""Show live progress for a detached local experiment."""

import json
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk


def main(path):
    window = tk.Tk()
    window.title("Llama 2 7B | RTX 3060")
    window.minsize(560, 180)
    panel = ttk.Frame(window, padding=18)
    panel.pack(fill="both", expand=True)
    stage = ttk.Label(panel, text="Waiting for experiment")
    stage.pack(anchor="w")
    bar = ttk.Progressbar(panel, mode="determinate", maximum=100)
    bar.pack(fill="x", pady=(10, 6))
    detail = ttk.Label(panel, text="", justify="left", wraplength=510)
    detail.pack(anchor="w")
    ttk.Button(panel, text="Open run logs", command=lambda: os.startfile(path.parent)).pack(anchor="w", pady=(12, 0))
    spinning = False

    def refresh():
        nonlocal spinning
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            window.after(750, refresh)
            return
        total = data.get("total", 0)
        current = data.get("current", 0)
        definite = bool(total or data.get("terminal"))
        if spinning and definite:
            bar.stop()
            spinning = False
        if not definite and not spinning:
            bar.configure(mode="indeterminate")
            bar.start(12)
            spinning = True
        stage.configure(text=data["stage"])
        count = ""
        if total:
            bar.configure(mode="determinate", value=100 * current / total)
            count = f"{current / 1e9:.2f} / {total / 1e9:.2f} GB" if data.get("unit") == "bytes" else f"{current} / {total}"
        eta = data.get("estimated_finish")
        if eta and not data.get("terminal"):
            count += f"    |    Estimated finish {eta[11:19]} local"
        elif not data.get("terminal") and not eta:
            count += "    |    ETA after first measured unit" if count else "Waiting for measurable progress"
        detail.configure(text=data.get("error") or count)
        if not data.get("terminal"):
            window.after(750, refresh)

    refresh()
    window.mainloop()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
