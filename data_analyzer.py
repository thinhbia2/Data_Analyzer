#!/usr/bin/env python3
"""
main_gui.py

A tabbed launcher for the attached Python GUI/tools:
- stacking_plots.py
- bias_plot.py
- sif_converter.py
- spectrum_plot.py

Put this file in the same folder as the four scripts, then run:

    python main_gui.py

Each tab launches the selected script in its own Python process. This is more
reliable than importing the scripts into one Tkinter process, because each
attached script owns its own Tk root/window and one script runs immediately on
import.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import Optional
import importlib

APP_DIR = Path(__file__).resolve().parent


TOOLS = [
    {
        "tab": "Bias plot",
        "module": "bias_plot",
        "class": "STSGUI",
    },
    {
        "tab": "SIF converter",
        "module": "sif_converter",
        "class": "SIFConverterGUI",
    },
    {
        "tab": "Spectrum plot",
        "module": "spectrum_plot",
        "class": "InteractiveCSVPlotter",
    },
    {
        "tab": "Stacking plots",
        "module": "stacking_plots",
        "class": "CSVPlotStackerApp",
    },
    {
        "tab": "Color Map",
        "module": "color_map",
        "class": "SpectrumHeatmapViewer",
    },
    {
        "tab": "APD Map plot",
        "module": "apd_map",
        "class": "IntensityColormapGUI",
    },
]

class EmbeddedTab(ttk.Frame):
    def __init__(self, master, module_name, class_name):
        super().__init__(master)
        self.pack_propagate(False)

        try:
            module = importlib.import_module(module_name)
            gui_class = getattr(module, class_name)
            self.app = gui_class(self)

        except Exception as exc:
            ttk.Label(
                self,
                text=f"Failed to load {module_name}.{class_name}\n\n{exc}",
                foreground="red",
                justify="left",
            ).pack(fill="both", expand=True, padx=20, pady=20)

class MainLauncher(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Data Analyzer")
        self.geometry("1200x1000")
        self.minsize(1000, 900)

        self.tabs: list[ScriptTab] = []

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self, padding=10)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        #ttk.Label(
        #    header,
        #    text="Data Analyzer",
        #    font=("Arial", 16, "bold"),
        #).grid(row=0, column=0, sticky="w")
        #
        #ttk.Label(
        #    header,
        #    text=f"Script folder: {APP_DIR}",
        #    wraplength=900,
        #).grid(row=1, column=0, sticky="w", pady=(4, 0))

        notebook = ttk.Notebook(self)
        notebook.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        for tool in TOOLS:
            tab = EmbeddedTab(
                notebook,
                module_name=tool["module"],
                class_name=tool["class"],
            )

            notebook.add(tab, text=tool["tab"])
            self.tabs.append(tab)

    def on_close(self) -> None:
        self.destroy()


if __name__ == "__main__":
    app = MainLauncher()
    app.mainloop()
