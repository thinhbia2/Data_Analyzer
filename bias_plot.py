#!/usr/bin/env python3
"""
STS .dat viewer and batch processor

Features
- Opens Nanonis-like STS .dat files containing a [DATA] block.
- Uses the first data column as x-axis bias voltage.
- Lets the user choose the y column.
- Supports filtering: None, Savitzky-Golay, Gaussian, Moving average, Median, Butterworth low-pass.
- Updates the plot interactively.
- Batch "Commit all" scans a folder for .dat files whose header contains:
      Experiment<TAB>bias spectroscopy
  then applies the selected filter to the selected y column and saves into:
      Result_yymmdd_hhmmss/<original_stem>_processed.csv
      Result_yymmdd_hhmmss/<original_stem>_processed.png

Dependencies
    pip install numpy pandas matplotlib scipy

SciPy is recommended. Without SciPy, only None and Moving average work.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional
from gui_utils import ScrollableFrame
import re
import numpy as np
import pandas as pd

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

try:
    from scipy.signal import savgol_filter, medfilt, butter, filtfilt
    from scipy.ndimage import gaussian_filter1d
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


@dataclass
class STSFile:
    path: Path
    header_lines: List[str]
    columns: List[str]
    data: pd.DataFrame


def read_sts_dat(path: str | Path) -> STSFile:
    """Read an STS .dat file with metadata followed by [DATA]."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    try:
        data_marker_idx = next(i for i, line in enumerate(lines) if line.strip() == "[DATA]")
    except StopIteration as exc:
        raise ValueError(f"No [DATA] block found in {path.name}") from exc

    header_lines = lines[:data_marker_idx + 1]
    if data_marker_idx + 1 >= len(lines):
        raise ValueError(f"No column header after [DATA] in {path.name}")

    data_text = "\n".join(lines[data_marker_idx + 1:])
    from io import StringIO
    df = pd.read_csv(StringIO(data_text), sep="\t", engine="python")

    # Drop fully empty columns that can appear if trailing tabs exist.
    df = df.dropna(axis=1, how="all")
    df = df.apply(pd.to_numeric, errors="coerce")

    if df.shape[1] < 2:
        raise ValueError(f"Need at least two data columns in {path.name}")

    return STSFile(path=path, header_lines=header_lines, columns=list(df.columns), data=df)


def is_bias_spectroscopy_file(path: str | Path) -> bool:
    """Return True if metadata says Experiment<TAB>bias spectroscopy."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                clean = line.strip().lower()
                if clean == "[data]":
                    return False
                parts = [p.strip().lower() for p in line.rstrip("\r\n").split("\t")]
                if len(parts) >= 2 and parts[0] == "experiment" and parts[1] == "bias spectroscopy":
                    return True
    except Exception:
        return False
    return False


def make_odd(n: int, minimum: int = 3) -> int:
    n = max(int(n), minimum)
    return n if n % 2 == 1 else n + 1


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    window = make_odd(window, 1)
    if window <= 1:
        return y.copy()
    kernel = np.ones(window, dtype=float) / window
    pad = window // 2
    ypad = np.pad(y, pad_width=pad, mode="edge")
    return np.convolve(ypad, kernel, mode="valid")


def apply_filter(
    x: np.ndarray,
    y: np.ndarray,
    method: str,
    window: int = 11,
    polyorder: int = 3,
    sigma: float = 2.0,
    cutoff: float = 0.08,
    butter_order: int = 3,
) -> np.ndarray:
    """Apply selected smoothing filter to y."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)

    mask = np.isfinite(y)
    if not mask.all():
        # Interpolate NaNs for filtering, then keep output finite where possible.
        idx = np.arange(len(y))
        if mask.sum() >= 2:
            y = np.interp(idx, idx[mask], y[mask])
        else:
            return y

    method = method.lower()
    n = len(y)
    if n < 3 or method == "none":
        return y.copy()

    if method == "average":
        window = min(make_odd(window, 1), n if n % 2 else n - 1)
        return moving_average(y, window)

    if not SCIPY_AVAILABLE:
        raise RuntimeError("SciPy is required for this filter. Install with: pip install scipy")

    if method == "savgol":
        window = min(make_odd(window, 3), n if n % 2 else n - 1)
        polyorder = int(polyorder)
        if polyorder >= window:
            polyorder = max(1, window - 1)
        return savgol_filter(y, window_length=window, polyorder=polyorder, mode="interp")

    if method == "gaussian":
        return gaussian_filter1d(y, sigma=max(float(sigma), 0.01), mode="nearest")

    if method == "median":
        window = min(make_odd(window, 3), n if n % 2 else n - 1)
        return medfilt(y, kernel_size=window)

    if method == "butterworth":
        # cutoff is normalized to Nyquist: 0 < cutoff < 1.
        cutoff = min(max(float(cutoff), 1e-4), 0.999)
        butter_order = max(1, int(butter_order))
        b, a = butter(butter_order, cutoff, btype="low", analog=False)
        # filtfilt avoids phase shift, important for STS peak positions.
        padlen = min(3 * max(len(a), len(b)), max(0, n - 2))
        return filtfilt(b, a, y, padlen=padlen)

    raise ValueError(f"Unknown filter method: {method}")


class STSGUI:
    def __init__(self, root) -> None:
        self.root = root
        if isinstance(self.root, tk.Tk):
            self.root.title("STS .dat Viewer and Batch Filter")
            self.root.geometry("1120x760")

        self.current: Optional[STSFile] = None
        self.folder = tk.StringVar(value=os.getcwd())
        self.x_column = tk.StringVar()
        self.y_column = tk.StringVar()
        self.method = tk.StringVar(value="Gaussian")
        self.window = tk.IntVar(value=11)
        self.polyorder = tk.IntVar(value=2)
        self.cutoff = tk.DoubleVar(value=0.08)
        self.show_raw = tk.BooleanVar(value=True)
        self.x_scale = tk.StringVar(value="Linear")
        self.y_scale = tk.StringVar(value="Linear")
        self.group_enable = tk.BooleanVar(value=False)
        self.group_start = tk.IntVar(value=1)
        self.group_end = tk.IntVar(value=10)
        self.limit_enable = tk.BooleanVar(value=True)
        self.limit_value = tk.DoubleVar(value=9e-15)

        self._build_ui()
        self._set_status("")

    def _build_ui(self) -> None:
        #controls = ttk.Frame(self.root, padding=8)
        #controls.pack(side=tk.LEFT, fill=tk.Y)
        scroll_controls = ScrollableFrame(self.root, width=300)
        scroll_controls.pack(side=tk.LEFT, fill=tk.Y)

        controls = ttk.Frame(scroll_controls.inner, padding=8)
        controls.pack(fill=tk.BOTH, expand=True)

        plot_frame = ttk.Frame(self.root, padding=4)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        file_row = ttk.Frame(controls)
        file_row.pack(fill=tk.X, pady=(0, 10))

        ttk.Button(file_row,text="Open .dat file",command=self.open_file,).pack(side=tk.LEFT)
        self.file_label = ttk.Label(file_row,text="No file loaded",)
        self.file_label.pack(side=tk.LEFT, padx=(8, 0))

        ttk.Separator(controls).pack(fill=tk.X, pady=8)

        axis_row = ttk.Frame(controls)
        axis_row.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(axis_row, text="X-axis").pack(side=tk.LEFT)

        self.x_combo = ttk.Combobox(
            axis_row,
            textvariable=self.x_column,
            state="readonly",
            width=22,
        )

        self.x_combo.pack(side=tk.LEFT, padx=(2, 2))
        self.x_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_plot())

        ttk.Label(axis_row, text="scale").pack(side=tk.LEFT)

        x_scale_combo = ttk.Combobox(
            axis_row,
            textvariable=self.x_scale,
            values=["Linear", "Log"],
            state="readonly",
            width=6,
        )

        x_scale_combo.pack(side=tk.LEFT, padx=(2, 0))
        x_scale_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_plot())

        y_row = ttk.Frame(controls)
        y_row.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(y_row, text="Y-axis").pack(side=tk.LEFT)

        self.y_combo = ttk.Combobox(
            y_row,
            textvariable=self.y_column,
            state="readonly",
            width=22,
        )

        self.y_combo.pack(side=tk.LEFT, padx=(2, 2))
        self.y_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_plot())

        ttk.Label(y_row, text="scale").pack(side=tk.LEFT)

        self.scale_combo = ttk.Combobox(
            y_row,
            textvariable=self.y_scale,
            values=["Linear", "Log"],
            state="readonly",
            width=6,
        )

        self.scale_combo.pack(side=tk.LEFT, padx=(2, 0))
        self.scale_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_plot())

        #ttk.Separator(controls).pack(fill=tk.X, pady=8)

        limit_frame = ttk.LabelFrame(controls)
        limit_frame.pack(fill=tk.X, pady=(2, 2))

        ttk.Checkbutton(
            limit_frame,
            text="Apply floor before filtering",
            variable=self.limit_enable,
            command=self.update_plot,
        ).pack(side=tk.LEFT)

        limit_entry = ttk.Entry(
            limit_frame,
            textvariable=self.limit_value,
            width=6,
        )
        limit_entry.pack(side=tk.LEFT, pady=(2,2))

        limit_entry.bind("<Return>",lambda e: self.update_plot())

        #ttk.Separator(controls).pack(fill=tk.X, pady=8)        
        
        filter_row1 = ttk.Frame(controls)
        filter_row1.pack(fill=tk.X, pady=(10, 2))

        ttk.Label(filter_row1, text="Filter Method").pack(side=tk.LEFT)

        methods = [
            "None",
            "SavGol",
            "Gaussian",
            "Average",
            "Median",
            "Butterworth",
        ]

        self.method_combo = ttk.Combobox(
            filter_row1,
            textvariable=self.method,
            values=methods,
            state="readonly",
            width=11,
        )

        self.method_combo.pack(side=tk.LEFT, padx=(4, 12))
        self.method_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_plot())

        ttk.Label(filter_row1, text="Window").pack(side=tk.LEFT)

        window_box = ttk.Spinbox(
            filter_row1,
            from_=1,
            to=999,
            textvariable=self.window,
            width=5,
            command=self.update_plot,
        )

        window_box.pack(side=tk.LEFT, padx=(4, 0))

        filter_row2 = ttk.Frame(controls)
        filter_row2.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(filter_row2, text="Order").pack(side=tk.LEFT)

        order_entry = ttk.Entry(filter_row2,textvariable=self.polyorder,
            width=8,
        )

        order_entry.pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(filter_row2, text="Cutoff").pack(side=tk.LEFT)

        cutoff_entry = ttk.Entry(
            filter_row2,
            textvariable=self.cutoff,
            width=8,
        )

        cutoff_entry.pack(side=tk.LEFT, padx=(4, 0))

        window_box.bind("<Return>", lambda _e: self.update_plot())
        window_box.bind("<FocusOut>", lambda _e: self.update_plot())

        order_entry.bind("<Return>", lambda _e: self.update_plot())
        order_entry.bind("<FocusOut>", lambda _e: self.update_plot())

        cutoff_entry.bind("<Return>", lambda _e: self.update_plot())
        cutoff_entry.bind("<FocusOut>", lambda _e: self.update_plot())

        ttk.Separator(controls).pack(fill=tk.X, pady=8)

        ttk.Checkbutton(controls, text="Show raw curve", variable=self.show_raw, command=self.update_plot).pack(anchor=tk.W, pady=8)
        ttk.Button(controls, text="Update plot", command=self.update_plot).pack(fill=tk.X, pady=3)
        ttk.Button(controls, text="Save current processed", command=self.save_current).pack(fill=tk.X, pady=3)

        ttk.Separator(controls).pack(fill=tk.X, pady=8)

        group_row = ttk.Frame(controls)
        group_row.pack(fill=tk.X, pady=(6, 6))

        ttk.Checkbutton(group_row,text="Group output",variable=self.group_enable,).pack(side=tk.LEFT)

        ttk.Label(group_row, text="From").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(group_row,textvariable=self.group_start,width=6,).pack(side=tk.LEFT)

        ttk.Label(group_row, text="to").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(group_row,textvariable=self.group_end,width=6,).pack(side=tk.LEFT)

        ttk.Button(controls, text="Commit all .dat in folder", command=self.commit_all).pack(fill=tk.X, pady=3)

        self.status = tk.StringVar()
        ttk.Label(controls, textvariable=self.status, wraplength=260, foreground="blue").pack(fill=tk.X, pady=8)

        self.fig = Figure(figsize=(7.5, 5.5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()

    def _add_spinbox(self, parent: ttk.Frame, label: str, variable: tk.Variable, from_: int, to: int) -> None:
        ttk.Label(parent, text=label).pack(anchor=tk.W, pady=(8, 0))
        sb = ttk.Spinbox(parent, from_=from_, to=to, textvariable=variable, width=10, command=self.update_plot)
        sb.pack(fill=tk.X, pady=2)
        sb.bind("<Return>", lambda _e: self.update_plot())
        sb.bind("<FocusOut>", lambda _e: self.update_plot())

    def _add_entry(self, parent: ttk.Frame, label: str, variable: tk.Variable) -> None:
        ttk.Label(parent, text=label).pack(anchor=tk.W, pady=(8, 0))
        ent = ttk.Entry(parent, textvariable=variable)
        ent.pack(fill=tk.X, pady=2)
        ent.bind("<Return>", lambda _e: self.update_plot())
        ent.bind("<FocusOut>", lambda _e: self.update_plot())

    def _set_status(self, text: str) -> None:
        self.status.set(text)
        self.root.update_idletasks()

    def open_file(self) -> None:
        filename = filedialog.askopenfilename(
            title="Open STS .dat file",
            filetypes=[("DAT files", "*.dat"), ("All files", "*.*")],
            initialdir=self.folder.get() or os.getcwd(),
        )
        if not filename:
            return
        try:
            self.current = read_sts_dat(filename)
            self.folder.set(str(Path(filename).parent))
            self.file_label.config(text=Path(filename).name)
            
            columns = self.current.columns
            self.x_combo["values"] = columns
            self.y_combo["values"] = columns

            if not self.x_column.get() or self.x_column.get() not in columns:
                self.x_column.set(columns[0])

            default_y = columns[1] if len(columns) > 1 else columns[0]

            if not self.y_column.get() or self.y_column.get() not in columns:
                self.y_column.set(default_y)
    
            self._set_status(f"Loaded {Path(filename).name}: {len(self.current.data)} rows")
            self.update_plot()
        except Exception as exc:
            messagebox.showerror("Open failed", str(exc))

    def current_filter_settings(self) -> dict:
        return {
            "method": self.method.get(),
            "window": int(self.window.get()),
            "polyorder": int(self.polyorder.get()),
            "sigma": float(self.polyorder.get()),
            "cutoff": float(self.cutoff.get()),
            "butter_order": int(self.polyorder.get()),
        }

    def apply_y_floor(self, y):
        if not self.limit_enable.get():
            return y

        limit = float(self.limit_value.get())

        y = np.asarray(y, dtype=float).copy()
        y[y < limit] = limit

        return y

    def filter_current(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
        if self.current is None:
            raise RuntimeError("No file loaded")
        x_name = self.x_column.get()
        y_name = self.y_column.get()
        if y_name not in self.current.data.columns:
            raise RuntimeError("Selected y column not found")
        x = self.current.data[x_name].to_numpy(dtype=float)
        y = self.current.data[y_name].to_numpy(dtype=float)
        y = self.apply_y_floor(y)
        yf = apply_filter(x, y, **self.current_filter_settings())
        return x, y, yf, x_name, y_name

    def output_label_for_y(self, y_column: str) -> str:
        """Return the requested y-axis/output label."""
        clean = y_column.strip()

        # Match things like:
        # LI Demod 1 X (A)
        # LI Demod 1 X [AVG] (A)
        # LI Demod 1 Y [00001] (A)
        # LI Demod 1 Y [xxxxx] (A)
        pattern = r"^LI\s+Demod\s+1\s+[XY](?:\s*\[[^\]]+\])?\s*\(A\)$"

        if re.match(pattern, clean, flags=re.IGNORECASE):
            return "dI/dV (a.u.)"

        return clean

    def _plot_curve(self, ax, x: np.ndarray, y: np.ndarray, label: str, **kwargs) -> None:
        """Plot while respecting linear/log y-scale safely."""
        if self.y_scale.get().lower() == "log":
            mask = np.isfinite(x) & np.isfinite(y) & (y > 0)
            ax.plot(x[mask], y[mask], label=label, **kwargs)
        else:
            ax.plot(x, y, label=label, **kwargs)

    def make_result_folder(self, base_folder: str | Path) -> Path:
        """Create Result_yymmdd_hhmmss folder under base_folder."""
        result_dir = Path(base_folder) / f"Result_{datetime.now().strftime('%y%m%d_%H%M%S')}"
        result_dir.mkdir(parents=True, exist_ok=False)
        return result_dir

    def update_plot(self) -> None:
        if self.current is None:
            return
        try:
            x, y, yf, x_name, y_name = self.filter_current()
        except Exception as exc:
            self._set_status(f"Filter error: {exc}")
            return

        self.ax.clear()
        y_label = self.output_label_for_y(y_name)
        if self.show_raw.get():
            self._plot_curve(self.ax, x, y, label=f"raw: {y_name}", alpha=0.55)
        self._plot_curve(self.ax, x, yf, label=f"filtered: {self.method.get()}", linewidth=1.8)
        self.ax.set_xscale("log" if self.x_scale.get().lower() == "log" else "linear")
        self.ax.set_yscale("log" if self.y_scale.get().lower() == "log" else "linear")
        self.ax.set_xlabel("Bias (V)")
        self.ax.set_ylabel(y_label)
        self.ax.set_title(self.current.path.name)
        #self.ax.grid(True, alpha=0.25)
        self.ax.grid(False)
        self.ax.legend()
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self._set_status("Plot updated.")

    def save_current(self) -> None:
        if self.current is None:
            messagebox.showinfo("No file", "Open a .dat file first.")
            return
        try:
            result_dir = self.make_result_folder(self.current.path.parent)
            self._save_processed(self.current, self.y_column.get(), result_dir)
            self._set_status(f"Saved current processed data and figure in {result_dir.name}.")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))

    def _save_processed(self, sts: STSFile, y_column: str, result_dir: Path) -> Tuple[Path, Path]:
        """Save processed x/y data as CSV and the corresponding figure into result_dir."""
        x_name = sts.columns[0]
        if y_column not in sts.data.columns:
            raise RuntimeError(f"Column {y_column!r} not found in {sts.path.name}")

        x = sts.data[x_name].to_numpy(dtype=float)
        y = sts.data[y_column].to_numpy(dtype=float)
        y = self.apply_y_floor(y)
        settings = self.current_filter_settings()
        yf = apply_filter(x, y, **settings)
                          
        # Requested output labels: save only x and processed y.
        x_out_label = "Bias (V)"
        y_out_label = self.output_label_for_y(y_column)
        out_df = pd.DataFrame({x_out_label: x, y_out_label: yf})

        csv_path = result_dir / f"{sts.path.stem}_processed.csv"
        png_path = result_dir / f"{sts.path.stem}_processed.png"

        # CSV header includes original file metadata/header and filter information.
        #with open(csv_path, "w", encoding="utf-8", newline="") as f:
        #    f.write(f"# Original file,{sts.path.name}\n")
        #    f.write(f"# Original x column,{x_name}\n")
        #    f.write(f"# Original y column,{y_column}\n")
        #    f.write(f"# Filter method,{settings['method']}\n")
        #    f.write(f"# Filter parameters,window={settings['window']}; polyorder={settings['polyorder']}; sigma={settings['sigma']}; cutoff={settings['cutoff']}; butter_order={settings['butter_order']}\n")
        #    f.write("# Original header follows\n")
        #    for line in sts.header_lines:
        #        f.write("# " + line.rstrip("\r\n") + "\n")
        #    out_df.to_csv(f,header=False, index=False, float_format="%.9E")
        out_df.to_csv(csv_path, index=False, header=True, float_format="%.9E")

        fig = Figure(figsize=(7, 5), dpi=160)
        ax = fig.add_subplot(111)
        if self.show_raw.get():
            if self.y_scale.get().lower() == "log":
                raw_mask = np.isfinite(x) & np.isfinite(y) & (y > 0)
                ax.plot(x[raw_mask], y[raw_mask], label=f"raw: {y_column}", alpha=0.55)
            else:
                ax.plot(x, y, label=f"raw: {y_column}", alpha=0.55)
        ax.set_xscale("log" if self.x_scale.get().lower() == "log" else "linear")
        if self.y_scale.get().lower() == "log":
            filt_mask = np.isfinite(x) & np.isfinite(yf) & (yf > 0)
            ax.plot(x[filt_mask], yf[filt_mask], label=f"filtered: {settings['method']}", linewidth=1.8)
            ax.set_yscale("log")
        else:
            ax.plot(x, yf, label=f"filtered: {settings['method']}", linewidth=1.8)
            ax.set_yscale("linear")

        ax.set_xlabel(x_out_label)
        ax.set_ylabel(y_out_label)
        ax.set_title(sts.path.name)
        #self.ax.grid(True, alpha=0.25)
        self.ax.grid(False)
        ax.legend()
        fig.tight_layout()
        fig.savefig(png_path)
        return csv_path, png_path

    def commit_all(self) -> None:
        folder = Path(self.folder.get())
        if not folder.exists():
            messagebox.showerror("Folder not found", str(folder))
            return
        if not self.y_column.get():
            messagebox.showinfo("No y column", "Open one representative file and choose a y-axis column first.")
            return

        dat_files = sorted(folder.glob("*.dat"))
        matched = [p for p in dat_files if is_bias_spectroscopy_file(p)]
        if not matched:
            messagebox.showinfo("No matches", "No .dat files found with header: Experiment<TAB>bias spectroscopy")
            return

        result_dir = self.make_result_folder(folder)
        ok = 0
        errors = []    
        grouped_sts = []
        start_idx = self.group_start.get()
        end_idx = self.group_end.get()
        for p in matched:
            try:
                sts = read_sts_dat(p)
                self._save_processed(sts, self.y_column.get(), result_dir)
                ok += 1
                if self.group_enable.get():
                    idx = self.extract_file_index(p)
                    if (idx is not None and start_idx <= idx <= end_idx):
                        grouped_sts.append(sts)
            except Exception as exc:
                errors.append(f"{p.name}: {exc}")

        if self.group_enable.get() and grouped_sts:
            group_name = f"{start_idx:05d}_{end_idx:05d}"
            self._save_grouped_processed(grouped_sts,self.y_column.get(),result_dir,group_name,)

        msg = f"Processed {ok}/{len(matched)} matching files. Saved in {result_dir.name}."
        if errors:
            msg += "\n\nErrors:\n" + "\n".join(errors[:10])
            if len(errors) > 10:
                msg += f"\n... and {len(errors) - 10} more."
        self._set_status(msg)
        messagebox.showinfo("Commit all complete", msg)

    def _save_grouped_processed(
        self,
        sts_files: list,
        y_column: str,
        result_dir: Path,
        group_name: str,
    ) -> None:
        """Save grouped processed curves into one CSV."""

        combined_df = pd.DataFrame()
        x_saved = False
        y_label = self.output_label_for_y(y_column)

        for sts in sts_files:
            x_name = sts.columns[0]

            if y_column not in sts.data.columns:
                continue

            x = sts.data[x_name].to_numpy(dtype=float)
            y = sts.data[y_column].to_numpy(dtype=float)

            y = self.apply_y_floor(y)
            yf = apply_filter(x,y,**self.current_filter_settings())

            # Save x only once
            if not x_saved:
                combined_df["Bias (V)"] = x
                x_saved = True

            # Add repeated y label columns
            new_col = pd.DataFrame({y_label: yf})

            combined_df = pd.concat(
                [combined_df, new_col],
                axis=1,
            )

        csv_path = result_dir / f"group_{group_name}.csv"

        combined_df.to_csv(
            csv_path,
            index=False,
            float_format="%.9E",
            lineterminator="\n",
        )
    
    def extract_file_index(self, path: Path) -> int | None:
        """
        Extract trailing numeric index from filename.

        Example:
            Bias spectroscopy00015.dat -> 15
        """
        match = re.search(r"(\d+)$", path.stem)
        if match:
            return int(match.group(1))
        return None

def main() -> None:
    app = STSGui()
    # Auto-open a file if passed on command line.
    if len(sys.argv) > 1:
        try:
            app.current = read_sts_dat(sys.argv[1])
            app.folder.set(str(Path(sys.argv[1]).parent))
            y_values = app.current.columns[1:]
            app.y_combo["values"] = y_values
            app.y_column.set(y_values[0])
            app.update_plot()
        except Exception as exc:
            messagebox.showerror("Open failed", str(exc))
    app.mainloop()


if __name__ == "__main__":
    main()
