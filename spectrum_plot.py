import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any
from datetime import datetime
from gui_utils import ScrollableFrame
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

try:
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import savgol_filter

    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


class InteractiveCSVPlotter:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        if isinstance(self.root, tk.Tk):
            self.root.title("Interactive CSV Plotter")
            self.root.geometry("1600x900")

        self.df: pd.DataFrame | None = None
        self.current_csv_path: Path | None = None
        self.numeric_columns: list[str] = []
        self.segments: list[dict[str, Any]] = []
        self.segment_count = 0
        self.reset_view_on_next_plot = True


        self.despike_method_var = tk.StringVar(value="hampel")
        self.despike_window_var = tk.StringVar(value="24")
        self.despike_threshold_var = tk.StringVar(value="4.5")
        self.despike_fill_var = tk.StringVar(value="interpolate")
        self.show_cleaned_points_var = tk.BooleanVar(value=False)

        self.show_points_var = tk.BooleanVar(value=False)
        self.show_smoothed_var = tk.BooleanVar(value=True)
        self.show_raw_line_var = tk.BooleanVar(value=True)
        self.show_spikes_var = tk.BooleanVar(value=False)

        self.x_scale_var = tk.StringVar(value="linear")
        self.y_scale_var = tk.StringVar(value="linear")
        self.x_major_var = tk.StringVar(value="")
        self.x_minor_var = tk.StringVar(value="")
        self.y_major_var = tk.StringVar(value="")
        self.y_minor_var = tk.StringVar(value="")

        self.title_var = tk.StringVar(value="")
        self.x_label_var = tk.StringVar(value="")
        self.y_label_var = tk.StringVar(value="")
        self.title_fontsize_var = tk.StringVar(value="14")
        self.label_fontsize_var = tk.StringVar(value="11")
        self.tick_fontsize_var = tk.StringVar(value="10")
        self.grid_on_var = tk.BooleanVar(value=False)
        
        self.export_size_var = tk.StringVar(value="2 column")
        self.export_width_var = tk.StringVar(value="7.2")
        self.export_height_var = tk.StringVar(value="5.0")
        self.export_dpi_var = tk.StringVar(value="300")

        self._build_ui()

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        scroll_controls = ScrollableFrame(outer, width=500)
        scroll_controls.pack(side=tk.LEFT, fill=tk.Y, expand=False, padx=(0, 8))
        scroll_controls.configure(width=540)
        scroll_controls.pack_propagate(False)

        controls = ttk.Frame(scroll_controls.inner, padding=10)
        controls.pack(fill="both", expand=True)

        plot_frame = ttk.Frame(outer, padding=(0, 10, 10, 10))
        plot_frame.pack(side=tk.LEFT, fill="both", expand=True)

        plot_frame.rowconfigure(0, weight=1)
        plot_frame.columnconfigure(0, weight=1)

        file_box = ttk.LabelFrame(controls, text="Data", padding=10)
        file_box.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        file_box.columnconfigure(1, weight=1)

        ttk.Button(file_box, text="Open CSV", command=self.load_csv).grid(
            row=0, column=0, sticky="ew", padx=(0, 8)
        )
        self.file_label = ttk.Label(file_box, text="No file loaded", wraplength=280)
        self.file_label.grid(row=0, column=1, sticky="w")

        column_box = ttk.LabelFrame(controls, text="Columns", padding=10)
        column_box.grid(row=1, column=0, sticky="ew", pady=(0, 5))
        column_box.columnconfigure(1, weight=1)

        ttk.Label(column_box, text="X column").grid(row=0, column=0, sticky="w")
        self.x_combo = ttk.Combobox(column_box, state="readonly")
        self.x_combo.grid(row=0, column=1, sticky="ew", pady=(0, 5))

        ttk.Label(column_box, text="Y column").grid(row=1, column=0, sticky="w")
        self.y_combo = ttk.Combobox(column_box, state="readonly")
        self.y_combo.grid(row=1, column=1, sticky="ew")

        pre_box = ttk.LabelFrame(controls, text="Despike", padding=10)
        pre_box.grid(row=2, column=0, sticky="ew", pady=(0, 5))
        for col in range(4):
            pre_box.columnconfigure(col, weight=1)

        ttk.Label(pre_box, text="Method").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            pre_box,
            textvariable=self.despike_method_var,
            state="readonly",
            values=["none", "hampel", "median_sigma", "gradient"],
        ).grid(row=0, column=1, sticky="ew", padx=(0, 6))

        ttk.Label(pre_box, text="Window").grid(row=0, column=2, sticky="w")
        ttk.Entry(pre_box, textvariable=self.despike_window_var).grid(
            row=0, column=3, sticky="ew"
        )

        ttk.Label(pre_box, text="Threshold").grid(
            row=1, column=0, sticky="w", pady=(5, 0)
        )
        ttk.Entry(pre_box, textvariable=self.despike_threshold_var).grid(
            row=1, column=1, sticky="ew", padx=(0, 5), pady=(5, 0)
        )

        ttk.Label(pre_box, text="Replace spikes with").grid(
            row=1, column=2, sticky="w", pady=(5, 0)
        )
        ttk.Combobox(
            pre_box,
            textvariable=self.despike_fill_var,
            state="readonly",
            values=["interpolate", "local_median", "nan"],
        ).grid(row=1, column=3, sticky="ew", pady=(5, 0))

        ttk.Checkbutton(
            pre_box,
            text="Show despiked line",
            variable=self.show_cleaned_points_var,
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(5, 0))

        ttk.Checkbutton(
            pre_box,
            text="Show detected spikes",
            variable=self.show_spikes_var
        ).grid(row=2, column=2, columnspan=2, sticky="w", pady=(5, 0))
        
        #ttk.Label(
        #    pre_box,
        #    text="Hampel is best for isolated cosmic-ray spikes. Window is odd number of points.",
        #    wraplength=300,
        #    justify="left",
        #).grid(row=2, column=2, columnspan=2, sticky="w", pady=(8, 0))

        seg_box = ttk.LabelFrame(controls, text="Smoothing", padding=5)
        seg_box.grid(row=3, column=0, sticky="nsew", pady=(0, 5))
        controls.rowconfigure(3, weight=1)
        seg_box.columnconfigure(0, weight=1)

        text_box = ttk.LabelFrame(controls, text="Labels / style", padding=10)
        text_box.grid(row=5, column=0, sticky="ew", pady=(0, 5))
        for col in range(2):
            text_box.columnconfigure(col, weight=1)

        title_row = ttk.Frame(text_box)
        title_row.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))

        ttk.Label(title_row, text="Title").pack(side=tk.LEFT)

        ttk.Entry(
            title_row,
            textvariable=self.title_var,
            width=30,
        ).pack(side=tk.LEFT, fill="x", expand=True, padx=(6, 0))

        label_row = ttk.Frame(text_box)
        label_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 4))

        ttk.Label(label_row, text="X label").pack(side=tk.LEFT)

        ttk.Entry(
            label_row,
            textvariable=self.x_label_var,
            width=20,
        ).pack(side=tk.LEFT, padx=(6, 12))

        ttk.Label(label_row, text="Y label").pack(side=tk.LEFT)

        ttk.Entry(
            label_row,
            textvariable=self.y_label_var,
            width=20,
        ).pack(side=tk.LEFT, padx=(6, 0))

        font_row = ttk.Frame(text_box)
        font_row.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 4))

        ttk.Label(font_row, text="Title").pack(side=tk.LEFT)

        ttk.Entry(
            font_row,
            textvariable=self.title_fontsize_var,
            width=6,
        ).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(font_row, text="Label").pack(side=tk.LEFT)

        ttk.Entry(
            font_row,
            textvariable=self.label_fontsize_var,
            width=6,
        ).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(font_row, text="Tick").pack(side=tk.LEFT)

        ttk.Entry(
            font_row,
            textvariable=self.tick_fontsize_var,
            width=6,
        ).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Checkbutton(
            font_row,
            text="Grid",
            variable=self.grid_on_var,
        ).pack(side=tk.LEFT, padx=(8, 0))

        header = ttk.Frame(seg_box)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        header.columnconfigure(0, weight=1)

        ttk.Label(
            header,
            text=("Use different smoothing for each x-ranges"),
            #wraplength=300,
            #justify="left",
        ).grid(row=0, column=0, sticky="w")

        ttk.Button(header, text="Add segment", command=self.add_segment_row).grid(
            row=0, column=1, sticky="w", pady=(8, 0)
        )

        segment_labels = ttk.Frame(seg_box)
        segment_labels.grid(row=1, column=0, sticky="ew", pady=(0, 4))

        segment_labels.columnconfigure(0, weight=0)
        segment_labels.columnconfigure(1, weight=2)
        segment_labels.columnconfigure(2, weight=1)
        segment_labels.columnconfigure(3, weight=1)
        segment_labels.columnconfigure(4, weight=2)
        segment_labels.columnconfigure(5, weight=2)
        segment_labels.columnconfigure(6, weight=0)

        ttk.Label(segment_labels, text="").grid(row=0, column=0)
        ttk.Label(segment_labels, text="Label").grid(row=0, column=1, sticky="w", padx=0)
        ttk.Label(segment_labels, text="X start").grid(row=0, column=2, sticky="w", padx=0)
        ttk.Label(segment_labels, text="X stop").grid(row=0, column=3, sticky="w", padx=0)
        ttk.Label(segment_labels, text="Method").grid(row=0, column=4, sticky="w", padx=0)
        ttk.Label(segment_labels, text="Strength").grid(row=0, column=5, sticky="w", padx=0)

        self.segment_container = ttk.Frame(seg_box)
        self.segment_container.grid(row=2, column=0, sticky="nsew")

        display_row = ttk.Frame(seg_box)
        display_row.grid(row=3, column=0, sticky="ew", pady=(8, 0))

        ttk.Checkbutton(
            display_row, text="Show raw points", variable=self.show_points_var
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(
            display_row, text="Show raw line", variable=self.show_raw_line_var
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(
            display_row,
            text="Show smoothed segments",
            variable=self.show_smoothed_var,
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        self.segment_container.columnconfigure(0, weight=1)

        axis_box = ttk.LabelFrame(controls, text="Axes and ticks", padding=10)
        axis_box.grid(row=4, column=0, sticky="ew", pady=(0, 10))
        for col in range(4):
            axis_box.columnconfigure(col, weight=1)

        x_row = ttk.Frame(axis_box)
        x_row.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 5))

        ttk.Label(x_row, text="X - Scale").pack(side=tk.LEFT)

        ttk.Combobox(
            x_row,
            textvariable=self.x_scale_var,
            state="readonly",
            values=["linear", "log"],
            width=10,
        ).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(x_row, text="Major step").pack(side=tk.LEFT)

        ttk.Entry(
            x_row,
            textvariable=self.x_major_var,
            width=8
        ).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(x_row, text="Minor step").pack(side=tk.LEFT)

        ttk.Entry(
            x_row,
            textvariable=self.x_minor_var,
            width=8
        ).pack(side=tk.LEFT, padx=(4, 0))

        y_row = ttk.Frame(axis_box)
        y_row.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(0, 5))

        ttk.Label(y_row, text="Y - Scale").pack(side=tk.LEFT)

        ttk.Combobox(
            y_row,
            textvariable=self.y_scale_var,
            state="readonly",
            values=["linear", "log"],
            width=10,
        ).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(y_row, text="Major step").pack(side=tk.LEFT)

        ttk.Entry(
            y_row,
            textvariable=self.y_major_var,
            width=8
        ).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(y_row, text="Minor step").pack(side=tk.LEFT)

        ttk.Entry(
            y_row,
            textvariable=self.y_minor_var,
            width=8
        ).pack(side=tk.LEFT, padx=(4, 0))

        export_box = ttk.LabelFrame(controls, text="Export", padding=10)
        export_box.grid(row=6, column=0, sticky="ew", pady=(0, 5))

        export_row = ttk.Frame(export_box)
        export_row.pack(fill="x")

        ttk.Label(export_row, text="Preset").pack(side=tk.LEFT)

        preset_combo = ttk.Combobox(
            export_row,
            textvariable=self.export_size_var,
            state="readonly",
            width=12,
            values=["1 column", "2 column", "custom"],
        )
        preset_combo.pack(side=tk.LEFT, padx=(4, 12))
        def update_export_preset(*_args):
            preset = self.export_size_var.get()

            if preset == "1 column":
                self.export_width_var.set("3.5")
                self.export_height_var.set("2.8")

            elif preset == "2 column":
                self.export_width_var.set("7.2")
                self.export_height_var.set("5.0")

        preset_combo.bind("<<ComboboxSelected>>", update_export_preset)

        ttk.Label(export_row, text="W").pack(side=tk.LEFT)

        ttk.Entry(
            export_row,
            textvariable=self.export_width_var,
            width=6,
        ).pack(side=tk.LEFT, padx=(2, 10))

        ttk.Label(export_row, text="H").pack(side=tk.LEFT)

        ttk.Entry(
            export_row,
            textvariable=self.export_height_var,
            width=6,
        ).pack(side=tk.LEFT, padx=(2, 10))

        ttk.Label(export_row, text="DPI").pack(side=tk.LEFT)

        ttk.Entry(
            export_row,
            textvariable=self.export_dpi_var,
            width=6,
        ).pack(side=tk.LEFT, padx=(2, 0))

        action_box = ttk.Frame(controls)
        action_box.grid(row=7, column=0, sticky="ew")
        for col in range(3):
            action_box.columnconfigure(col, weight=1)

        ttk.Button(
            action_box, text="Plot / Refresh", command=self.update_plot
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(
            action_box, text="Save", command=self.save_current_outputs
        ).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(
            action_box, text="Commit all", command=self.commit_all_csvs
        ).grid(row=0, column=2, sticky="ew", padx=(4, 0))

        self.status_var = tk.StringVar(value="")
        #ttk.Label(
        #    controls,
        #    textvariable=self.status_var,
        #    wraplength=300,
        #    foreground="#444444",
        #).grid(row=7, column=0, sticky="ew", pady=(10, 0))

        self.figure = Figure(figsize=(9, 7), dpi=100)
        self.ax = self.figure.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=0, column=0, sticky="nsew")

        toolbar_frame = ttk.Frame(plot_frame)
        toolbar_frame.grid(row=1, column=0, sticky="ew")
        NavigationToolbar2Tk(self.canvas, toolbar_frame)

        self.add_segment_row()

    def load_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose CSV file",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return

        try:
            df = pd.read_csv(path)
        except Exception as exc:
            messagebox.showerror("CSV error", f"Could not read the CSV file.\n\n{exc}")
            return

        if df.empty:
            messagebox.showwarning("Empty file", "The CSV file is empty.")
            return

        numeric_columns = [
            col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])
        ]
        if len(numeric_columns) < 2:
            messagebox.showwarning(
                "Need numeric data",
                "The CSV must contain at least two numeric columns for x and y.",
            )
            return

        self.df = df
        self.current_csv_path = Path(path)
        self.numeric_columns = numeric_columns
        self.file_label.config(text=Path(path).name)

        self.x_combo["values"] = numeric_columns
        self.y_combo["values"] = numeric_columns
        self.x_combo.set(numeric_columns[0])
        self.y_combo.set(numeric_columns[1])

        self.x_label_var.set(numeric_columns[0])
        self.y_label_var.set(numeric_columns[1])
        self.title_var.set(f"{numeric_columns[1]} vs {numeric_columns[0]}")

        self.reset_view_on_next_plot = True

        self.status_var.set(f"Loaded {len(df)} rows and {len(df.columns)} columns.")
        self.update_plot()

    def add_segment_row(self) -> None:
        frame = ttk.Frame(self.segment_container, padding=(0, 2))
        frame.grid(row=self.segment_count, column=0, sticky="ew")
      
        frame.columnconfigure(0, weight=0)
        frame.columnconfigure(1, weight=2)
        frame.columnconfigure(2, weight=1)
        frame.columnconfigure(3, weight=1)
        frame.columnconfigure(4, weight=2)
        frame.columnconfigure(5, weight=1)
        frame.columnconfigure(6, weight=0)

        enabled_var = tk.BooleanVar(value=True)
        start_var = tk.StringVar(value="")
        end_var = tk.StringVar(value="")
        method_var = tk.StringVar(value="gaussian")
        strength_var = tk.StringVar(value="2")
        label_var = tk.StringVar(value=f"segment_{self.segment_count + 1}")

        ttk.Checkbutton(frame, variable=enabled_var).grid(row=0, column=0, sticky="w")
        ttk.Entry(frame, textvariable=label_var, width=4).grid(
            row=0, column=1, sticky="ew", padx=1
        )
        ttk.Entry(frame, textvariable=start_var, width=4).grid(
            row=0, column=2, sticky="ew", padx=1
        )
        ttk.Entry(frame, textvariable=end_var, width=4).grid(
            row=0, column=3, sticky="ew", padx=1
        )
        ttk.Combobox(
            frame,
            textvariable=method_var,
            state="readonly",
            values=["none", "average", "savgol", "gaussian"],
            width=4,
        ).grid(row=0, column=4, sticky="ew", padx=1)
        ttk.Entry(frame, textvariable=strength_var, width=3).grid(
            row=0, column=5, sticky="ew", padx=1
        )
        ttk.Button(
            frame,
            text="Remove",
            command=lambda f=frame: self.remove_segment_row(f),
        ).grid(row=0, column=6, sticky="ew", padx=(1, 0))

        #if self.segment_count == 0:
        #    labels = ttk.Frame(self.segment_container)
        #    labels.grid(row=999, column=0, sticky="ew", pady=(6, 0))
        #    for i in range(6):
        #        labels.columnconfigure(i, weight=1)
        #    ttk.Label(labels, text="Label").grid(row=0, column=1, sticky="w")
        #    ttk.Label(labels, text="X start").grid(row=0, column=2, sticky="w")
        #    ttk.Label(labels, text="X end").grid(row=0, column=3, sticky="w")
        #    ttk.Label(labels, text="Method").grid(row=0, column=4, sticky="w")
        #    ttk.Label(labels, text="Strength").grid(row=0, column=5, sticky="w")

        self.segments.append(
            {
                "frame": frame,
                "enabled_var": enabled_var,
                "label_var": label_var,
                "start_var": start_var,
                "end_var": end_var,
                "method_var": method_var,
                "strength_var": strength_var,
            }
        )
        self.segment_count += 1

    def remove_segment_row(self, frame: ttk.Frame) -> None:
        for segment in self.segments:
            if segment["frame"] == frame:
                self.segments.remove(segment)
                break
        frame.destroy()

    @staticmethod
    def _parse_float(value: str) -> float | None:
        value = value.strip()
        if value == "":
            return None
        return float(value)

    @staticmethod
    def _odd_int_at_least_3(value: float) -> int:
        n = max(3, int(round(value)))
        if n % 2 == 0:
            n += 1
        return n

    def _apply_smoothing(
        self, y_values: np.ndarray, method: str, strength_value: str
    ) -> np.ndarray:
        valid_mask = np.isfinite(y_values)
        if np.count_nonzero(valid_mask) < 3 or method == "none":
            return y_values.copy()

        y_work = y_values.copy()
        if not np.all(valid_mask):
            idx = np.arange(len(y_work), dtype=float)
            y_work[~valid_mask] = np.interp(
                idx[~valid_mask], idx[valid_mask], y_work[valid_mask]
            )

        try:
            strength = float(strength_value)
        except ValueError:
            strength = 7.0

        if method == "average":
            window = self._odd_int_at_least_3(strength)
            window = min(
                window, len(y_work) if len(y_work) % 2 == 1 else len(y_work) - 1
            )
            window = max(window, 3)
            kernel = np.ones(window) / window
            pad = window // 2
            padded = np.pad(y_work, pad_width=pad, mode="edge")
            return np.convolve(padded, kernel, mode="valid")

        if method == "savgol":
            if not SCIPY_AVAILABLE:
                raise RuntimeError("SciPy is required for Savitzky-Golay smoothing.")
            window = self._odd_int_at_least_3(strength)
            max_window = len(y_work) if len(y_work) % 2 == 1 else len(y_work) - 1
            window = min(window, max_window)
            if window < 3:
                return y_work.copy()
            polyorder = min(3, window - 1)
            return savgol_filter(y_work, window_length=window, polyorder=polyorder)

        if method == "gaussian":
            if not SCIPY_AVAILABLE:
                raise RuntimeError("SciPy is required for Gaussian smoothing.")
            sigma = max(0.1, strength)
            return gaussian_filter1d(y_work, sigma=sigma)

        return y_work.copy()

    def _rolling_median_mad(
        self, y_values: np.ndarray, window: int
    ) -> tuple[np.ndarray, np.ndarray]:
        series = pd.Series(y_values)
        med = (
            series.rolling(window=window, center=True, min_periods=1)
            .median()
            .to_numpy(dtype=float)
        )
        abs_dev = np.abs(y_values - med)
        mad = (
            pd.Series(abs_dev)
            .rolling(window=window, center=True, min_periods=1)
            .median()
            .to_numpy(dtype=float)
        )
        return med, mad

    def _despike(
        self, x_values: np.ndarray, y_values: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        method = self.despike_method_var.get().strip()
        if method == "none" or len(y_values) < 5:
            return y_values.copy(), np.zeros(len(y_values), dtype=bool)

        try:
            window = self._odd_int_at_least_3(float(self.despike_window_var.get()))
        except ValueError:
            window = 9

        try:
            threshold = float(self.despike_threshold_var.get())
        except ValueError:
            threshold = 4.5

        y_clean = y_values.copy().astype(float)
        spike_mask = np.zeros(len(y_clean), dtype=bool)

        if method == "hampel":
            med, mad = self._rolling_median_mad(y_clean, window)
            scale = 1.4826 * mad
            scale[scale <= 1e-12] = (
                np.nanmedian(scale[scale > 1e-12]) if np.any(scale > 1e-12) else 1.0
            )
            score = np.abs(y_clean - med) / scale
            spike_mask = score > threshold
            replacement = med

        elif method == "median_sigma":
            med, _ = self._rolling_median_mad(y_clean, window)
            resid = y_clean - med
            robust_sigma = 1.4826 * np.nanmedian(np.abs(resid - np.nanmedian(resid)))
            if not np.isfinite(robust_sigma) or robust_sigma <= 1e-12:
                std_val = np.nanstd(resid)
                robust_sigma = std_val if std_val > 0 else 1.0
            spike_mask = np.abs(resid) > threshold * robust_sigma
            replacement = med

        elif method == "gradient":
            dx = np.diff(x_values)
            dx[dx == 0] = np.nan
            grad = np.diff(y_clean) / dx
            grad = np.insert(grad, 0, grad[0] if len(grad) else 0.0)
            med, mad = self._rolling_median_mad(grad, window)
            scale = 1.4826 * mad
            scale[scale <= 1e-12] = (
                np.nanmedian(scale[scale > 1e-12]) if np.any(scale > 1e-12) else 1.0
            )
            spike_mask = np.abs(grad - med) / scale > threshold
            replacement, _ = self._rolling_median_mad(y_clean, window)

        else:
            return y_clean, spike_mask

        fill_mode = self.despike_fill_var.get().strip()
        if np.any(spike_mask):
            if fill_mode == "nan":
                y_clean[spike_mask] = np.nan
            elif fill_mode == "local_median":
                y_clean[spike_mask] = replacement[spike_mask]
            else:
                y_clean[spike_mask] = np.nan
                valid = np.isfinite(y_clean)
                if np.count_nonzero(valid) >= 2:
                    idx = np.arange(len(y_clean), dtype=float)
                    y_clean[~valid] = np.interp(
                        idx[~valid], idx[valid], y_clean[valid]
                    )
                else:
                    y_clean[spike_mask] = replacement[spike_mask]

        return y_clean, spike_mask

    def _set_tick_spacing(self, axis: str, major: str, minor: str) -> None:
        axis_obj = self.ax.xaxis if axis == "x" else self.ax.yaxis

        if major.strip():
            major_step = float(major)
            if major_step <= 0:
                raise ValueError(f"{axis.upper()} major tick step must be > 0")
            axis_obj.set_major_locator(MultipleLocator(major_step))

        if minor.strip():
            minor_step = float(minor)
            if minor_step <= 0:
                raise ValueError(f"{axis.upper()} minor tick step must be > 0")
            axis_obj.set_minor_locator(MultipleLocator(minor_step))
        elif major.strip():
            axis_obj.set_minor_locator(AutoMinorLocator())

    def _validate_for_log_scale(self, x: np.ndarray, y: np.ndarray) -> None:
        if self.x_scale_var.get() == "log" and np.any(x <= 0):
            raise ValueError("X contains non-positive values, so log scale cannot be used.")
        if self.y_scale_var.get() == "log" and np.any(y <= 0):
            raise ValueError("Y contains non-positive values, so log scale cannot be used.")

    def _collect_plot_state(self) -> dict[str, Any]:
        return {
            "x_col": self.x_combo.get(),
            "y_col": self.y_combo.get(),
            "x_scale": self.x_scale_var.get(),
            "y_scale": self.y_scale_var.get(),
            "x_major": self.x_major_var.get(),
            "x_minor": self.x_minor_var.get(),
            "y_major": self.y_major_var.get(),
            "y_minor": self.y_minor_var.get(),
            "show_points": self.show_points_var.get(),
            "show_raw_line": self.show_raw_line_var.get(),
            "show_smoothed": self.show_smoothed_var.get(),
            "show_spikes": self.show_spikes_var.get(),
            "despike_method": self.despike_method_var.get(),
            "despike_window": self.despike_window_var.get(),
            "despike_threshold": self.despike_threshold_var.get(),
            "despike_fill": self.despike_fill_var.get(),
            "show_cleaned": self.show_cleaned_points_var.get(),
            "title": self.title_var.get(),
            "x_label": self.x_label_var.get(),
            "y_label": self.y_label_var.get(),
            "title_fontsize": self.title_fontsize_var.get(),
            "label_fontsize": self.label_fontsize_var.get(),
            "tick_fontsize": self.tick_fontsize_var.get(),
            "grid_on": self.grid_on_var.get(),
            "segments": [
                {
                    "enabled": seg["enabled_var"].get(),
                    "label": seg["label_var"].get(),
                    "start": seg["start_var"].get(),
                    "end": seg["end_var"].get(),
                    "method": seg["method_var"].get(),
                    "strength": seg["strength_var"].get(),
                }
                for seg in self.segments
            ],
        }

    def _build_processed_dataframe(
        self,
        df: pd.DataFrame,
        state: dict[str, Any],
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x_col = state["x_col"]
        y_col = state["y_col"]

        work = df[[x_col, y_col]].dropna().copy()
        #work = work.sort_values(by=x_col)

        x = work[x_col].to_numpy(dtype=float)
        y = work[y_col].to_numpy(dtype=float)

        original_method = self.despike_method_var.get()
        original_window = self.despike_window_var.get()
        original_threshold = self.despike_threshold_var.get()
        original_fill = self.despike_fill_var.get()

        self.despike_method_var.set(state["despike_method"])
        self.despike_window_var.set(state["despike_window"])
        self.despike_threshold_var.set(state["despike_threshold"])
        self.despike_fill_var.set(state["despike_fill"])

        y_despiked, spike_mask = self._despike(x, y)

        self.despike_method_var.set(original_method)
        self.despike_window_var.set(original_window)
        self.despike_threshold_var.set(original_threshold)
        self.despike_fill_var.set(original_fill)

        y_processed = y_despiked.copy()
        segment_labels = np.full(len(work), "", dtype=object)

        for segment in state["segments"]:
            if not segment["enabled"]:
                continue

            start = self._parse_float(segment["start"])
            end = self._parse_float(segment["end"])

            if start is None and end is None:
                mask = np.ones_like(x, dtype=bool)
            elif start is None:
                mask = x <= end
            elif end is None:
                mask = x >= start
            else:
                lo, hi = sorted([start, end])
                mask = (x >= lo) & (x <= hi)

            if np.count_nonzero(mask) < 2:
                continue

            y_processed[mask] = self._apply_smoothing(
                y_despiked[mask],
                segment["method"],
                segment["strength"],
            )
            segment_labels[mask] = str(segment["label"] or segment["method"])

        out = work.copy()
        out["raw_y"] = y
        out["despiked_y"] = y_despiked
        out["processed_y"] = y_processed
        out["is_spike"] = spike_mask
        out["segment_label"] = segment_labels

        return out, x, y, y_despiked, y_processed

    def _apply_axes_style(
        self,
        state: dict[str, Any],
        preserve_view: bool,
        saved_xlim: tuple[float, float] | None = None,
        saved_ylim: tuple[float, float] | None = None,
    ) -> None:
        self.ax.set_xscale(state["x_scale"])
        self.ax.set_yscale(state["y_scale"])

        self.ax.set_xlabel(
            state["x_label"] or state["x_col"],
            fontsize=float(state["label_fontsize"] or 11),
        )
        self.ax.set_ylabel(
            state["y_label"] or state["y_col"],
            fontsize=float(state["label_fontsize"] or 11),
        )

        title_text = state["title"].strip()

        if title_text:
            self.ax.set_title(
                title_text,
                fontsize=float(state["title_fontsize"] or 14),
            )
        else:
            self.ax.set_title("")

        self.ax.tick_params(
            axis="both",
            which="both",
            labelsize=float(state["tick_fontsize"] or 10),
        )

        if state["grid_on"]:
            self.ax.grid(True, which="major", alpha=0.45)
            self.ax.grid(True, which="minor", alpha=0.2)
        else:
            self.ax.grid(False)

        self._set_tick_spacing("x", state["x_major"], state["x_minor"])
        self._set_tick_spacing("y", state["y_major"], state["y_minor"])

        if (
            preserve_view
            and not self.reset_view_on_next_plot
            and saved_xlim is not None
            and saved_ylim is not None
        ):
            try:
                self.ax.set_xlim(saved_xlim)
                self.ax.set_ylim(saved_ylim)
                return
            except Exception:
                pass

        self.ax.relim()
        self.ax.autoscale_view()

    def _plot_from_state(
        self,
        df: pd.DataFrame,
        state: dict[str, Any],
        preserve_view: bool = True,
        show_legend: bool = True,
    ) -> pd.DataFrame:
        processed_df, x, y, y_despiked, y_processed = self._build_processed_dataframe(
            df, state
        )
        self._validate_for_log_scale(x, y_processed)

        saved_xlim = None
        saved_ylim = None
        if preserve_view and not self.reset_view_on_next_plot:
            try:
                saved_xlim = self.ax.get_xlim()
                saved_ylim = self.ax.get_ylim()
            except Exception:
                saved_xlim = None
                saved_ylim = None

        self.ax.clear()
        self._apply_axes_style(
            state,
            preserve_view=preserve_view,
            saved_xlim=saved_xlim,
            saved_ylim=saved_ylim,
        )

        if state["show_raw_line"]:
            self.ax.plot(x, y, linewidth=1.0, alpha=0.45, label="raw line")

        if state["show_points"]:
            self.ax.plot(
                x,
                y,
                linestyle="None",
                marker="o",
                markersize=3,
                alpha=0.6,
                label="raw points",
            )

        if state["show_cleaned"]:
            self.ax.plot(x, y_despiked, linewidth=1.8, alpha=0.9, label="despiked line")

        spike_mask = processed_df["is_spike"].to_numpy(dtype=bool)
        if state["show_spikes"] and np.any(spike_mask):
            self.ax.scatter(
                x[spike_mask],
                y[spike_mask],
                s=28,
                marker="x",
                alpha=0.9,
                label="detected spikes",
            )

        if state["show_smoothed"]:
            self.ax.plot(x, y_processed, linewidth=2.2, alpha=0.95, label="processed")

        if show_legend:
            handles, labels = self.ax.get_legend_handles_labels()

            seen = set()
            unique_handles = []
            unique_labels = []

            for handle, label in zip(handles, labels):
                if label not in seen:
                    seen.add(label)
                    unique_handles.append(handle)
                    unique_labels.append(label)

            if len(unique_labels) > 1:
                self.ax.legend(unique_handles, unique_labels, loc="best")
        if (
            preserve_view
            and not self.reset_view_on_next_plot
            and saved_xlim is not None
            and saved_ylim is not None
        ):
            try:
                self.ax.set_xlim(saved_xlim)
                self.ax.set_ylim(saved_ylim)
            except Exception:
                pass

        return processed_df

    def _get_current_view_mask(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        try:
            xlim = self.ax.get_xlim()
            ylim = self.ax.get_ylim()
        except Exception:
            return np.ones_like(x, dtype=bool)

        mask = np.isfinite(x) & np.isfinite(y)
        mask &= (x >= min(xlim)) & (x <= max(xlim))
        mask &= (y >= min(ylim)) & (y <= max(ylim))
        return mask

    def _process_xy_series(
        self,
        x: np.ndarray,
        y: np.ndarray,
        state: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        y_despiked, spike_mask = self._despike(x, y)

        y_processed = y_despiked.copy()

        for segment in state["segments"]:
            if not segment["enabled"]:
                continue

            start = self._parse_float(segment["start"])
            end = self._parse_float(segment["end"])

            if start is None and end is None:
                mask = np.ones_like(x, dtype=bool)
            elif start is None:
                mask = x <= end
            elif end is None:
                mask = x >= start
            else:
                lo, hi = sorted([start, end])
                mask = (x >= lo) & (x <= hi)

            if np.count_nonzero(mask) < 2:
                continue

            y_processed[mask] = self._apply_smoothing(
                y_despiked[mask],
                segment["method"],
                segment["strength"],
            )

        return y_processed, spike_mask

    def _get_export_size(self) -> tuple[float, float]:
        preset = self.export_size_var.get()

        if preset == "1 column":
            return 3.5, 2.8

        if preset == "2 column":
            return 7.2, 5.0

        try:
            w = float(self.export_width_var.get())
            h = float(self.export_height_var.get())
            return w, h
        except Exception:
            return 3.5, 2.8

    def _export_outputs_for_dataframe(
        self,
        df: pd.DataFrame,
        source_path: Path,
        output_dir: Path,
        state: dict[str, Any],
        use_current_view: bool,
    ) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)

        x_col = state["x_col"]

        y_columns = [
            col for col in df.columns
            if col != x_col and pd.api.types.is_numeric_dtype(df[col])
        ]

        if not y_columns:
            raise ValueError("No numeric intensity columns found.")

        csv_out = output_dir / f"{source_path.stem}_processed.csv"
        with open(source_path, "r", encoding="utf-8") as f:
            original_headers = f.readline().strip().split(",")
            original_y_headers = original_headers[1:]

        export_df = pd.DataFrame()
        first_png_out: Path | None = None

        for col_index, y_col in enumerate(y_columns):
            temp_state = state.copy()
            temp_state["y_col"] = y_col
            original_y_label = original_y_headers[col_index]
            temp_state["y_label"] = original_y_label
            temp_state["title"] = state["title"]

            processed_df, x, _, _, y_processed = self._build_processed_dataframe(
                df,
                temp_state,
            )

            if use_current_view and col_index == 0:
                view_mask = self._get_current_view_mask(x, y_processed)
            else:
                view_mask = np.ones_like(x, dtype=bool)

            if col_index == 0:
                export_df[x_col] = processed_df.loc[view_mask, x_col].to_numpy()

            # Keep original column label exactly
            export_df[y_col] = processed_df.loc[view_mask, "processed_y"].to_numpy()

            png_out = output_dir / f"{source_path.stem}_{col_index+1}_processed.png"

            if first_png_out is None:
                first_png_out = png_out

            self.ax.clear()
            self.ax.set_xscale(state["x_scale"])
            self.ax.set_yscale(state["y_scale"])

            self.ax.set_xlabel(
                state["x_label"] or x_col,
                fontsize=float(state["label_fontsize"] or 11),
            )
            self.ax.set_ylabel(
                original_y_label,
                fontsize=float(state["label_fontsize"] or 11),
            )

            title_text = state["title"].strip()

            if title_text:
                self.ax.set_title(
                    title_text,
                    fontsize=float(state["title_fontsize"] or 14),
                )
            else:
                self.ax.set_title("")

            self.ax.tick_params(
                axis="both",
                which="both",
                labelsize=float(state["tick_fontsize"] or 10),
            )

            if state["grid_on"]:
                self.ax.grid(True, which="major", alpha=0.45)
                self.ax.grid(True, which="minor", alpha=0.2)
            else:
                self.ax.grid(False)

            self._set_tick_spacing("x", state["x_major"], state["x_minor"])
            self._set_tick_spacing("y", state["y_major"], state["y_minor"])

            x_export = processed_df.loc[view_mask, x_col].to_numpy(dtype=float)
            y_export = processed_df.loc[view_mask, "processed_y"].to_numpy(dtype=float)

            self.ax.plot(x_export, y_export, linewidth=2.2, alpha=0.95)

            self.ax.relim()
            self.ax.autoscale_view()

            fig_w, fig_h = self._get_export_size()

            try:
                dpi = int(float(self.export_dpi_var.get()))
            except Exception:
                dpi = 300

            old_size = self.figure.get_size_inches()

            self.figure.set_size_inches(fig_w, fig_h)

            self.figure.tight_layout()

            self.figure.savefig(
                png_out,
                dpi=dpi,
                bbox_inches="tight",
            )

            self.figure.set_size_inches(old_size)

        export_df.columns = original_headers[:len(export_df.columns)]
        export_df.to_csv(csv_out, index=False)

        if self.df is not None:
            restore_state = self._collect_plot_state()
            self._plot_from_state(
                self.df,
                restore_state,
                preserve_view=True,
                show_legend=True,
            )
            self.figure.tight_layout()
            self.canvas.draw_idle()

        return csv_out, first_png_out

    def save_current_outputs(self) -> None:
        if self.df is None or self.current_csv_path is None:
            messagebox.showwarning("No data", "Load a CSV file first.")
            return

        try:
            state = self._collect_plot_state()

            output_dir = self.current_csv_path.parent

            csv_out, png_out = self._export_outputs_for_dataframe(
                self.df,
                self.current_csv_path,
                output_dir,
                state,
                use_current_view=True,
            )
            self.status_var.set(f"Saved: {csv_out.name} and {png_out.name}")
        except Exception as exc:
            messagebox.showerror("Save error", str(exc))

    def commit_all_csvs(self) -> None:
        if self.current_csv_path is None:
            messagebox.showwarning("No data", "Load a CSV file first.")
            return

        try:
            state = self._collect_plot_state()
            folder = self.current_csv_path.parent
            timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
            result_dir = folder / f"Results_{timestamp}"
            csv_files = sorted(p for p in folder.glob("*.csv") if p.is_file())

            if not csv_files:
                messagebox.showwarning(
                    "No CSV files", "No CSV files found in the current folder."
                )
                return

            processed_count = 0
            skipped: list[str] = []

            for csv_path in csv_files:
                try:
                    df = pd.read_csv(csv_path)

                    if state["x_col"] not in df.columns or state["y_col"] not in df.columns:
                        skipped.append(f"{csv_path.name} (missing selected columns)")
                        continue

                    numeric_columns = [
                        col
                        for col in df.columns
                        if pd.api.types.is_numeric_dtype(df[col])
                    ]
                    if len(numeric_columns) < 2:
                        skipped.append(f"{csv_path.name} (not enough numeric columns)")
                        continue

                    self._export_outputs_for_dataframe(
                        df,
                        csv_path,
                        result_dir,
                        state,
                        use_current_view=False,
                    )
                    processed_count += 1

                except Exception as exc:
                    skipped.append(f"{csv_path.name} ({exc})")

            status = f"Commit all finished. Processed {processed_count} file(s)."
            if skipped:
                status += " Skipped: " + "; ".join(skipped[:5])

            self.status_var.set(status)

        except Exception as exc:
            messagebox.showerror("Commit all error", str(exc))

    def update_plot(self) -> None:
        if self.df is None:
            return

        try:
            state = self._collect_plot_state()
            processed_df = self._plot_from_state(
                self.df,
                state,
                preserve_view=True,
                show_legend=True,
            )

            self.figure.tight_layout()
            self.canvas.draw_idle()

            self.reset_view_on_next_plot = False

            spike_count = int(processed_df["is_spike"].sum())
            self.status_var.set(
                f"Plotted {len(processed_df)} points. Detected spikes: {spike_count}."
            )

        except Exception as exc:
            self.status_var.set(f"Error: {exc}")
            messagebox.showerror("Plot error", str(exc))


def main() -> None:
    root = tk.Tk()
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass

    app = InteractiveCSVPlotter(root)
    root.mainloop()


if __name__ == "__main__":
    main()