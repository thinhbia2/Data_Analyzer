import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import Normalize, LogNorm
from matplotlib.ticker import FixedLocator


CMAP_GROUPS = {
    "Perceptually Uniform Sequential": [
        "viridis", "plasma", "inferno", "magma", "cividis"
    ],
    "Sequential": [
        "Greys", "Purples", "Blues", "Greens", "Oranges", "Reds",
        "YlOrBr", "YlOrRd", "OrRd", "PuRd", "RdPu", "BuPu",
        "GnBu", "PuBu", "YlGnBu", "PuBuGn", "BuGn", "YlGn"
    ],
    "Sequential 2": [
        "binary", "gist_yarg", "gist_gray", "gray", "bone",
        "pink", "spring", "summer", "autumn", "winter",
        "cool", "Wistia", "hot", "afmhot", "gist_heat", "copper"
    ],
    "Diverging": [
        "PiYG", "PRGn", "BrBG", "PuOr", "RdGy", "RdBu",
        "RdYlBu", "RdYlGn", "Spectral", "coolwarm", "bwr", "seismic",
        "berlin", "managua", "vanimo"
    ],
    "Cyclic": [
        "twilight", "twilight_shifted", "hsv"
    ],
    "Qualitative": [
        "Pastel1", "Pastel2", "Paired", "Accent",
        "Dark2", "Set1", "Set2", "Set3",
        "tab10", "tab20", "tab20b", "tab20c"
    ],
    "Miscellaneous": [
        "flag", "prism", "ocean", "gist_earth", "terrain", "gist_stern",
        "gnuplot", "gnuplot2", "CMRmap", "cubehelix", "brg", "gist_rainbow", 
        "rainbow", "jet", "turbo", "nipy_spectral", "gist_ncar"
    ],
}


class IntensityColormapGUI:
    def __init__(self, root):
        self.root = root
        if isinstance(self.root, tk.Tk):
            self.root.title("2D Intensity Colormap Viewer")
            self.root.geometry("1280x900")

        self.data = np.zeros((100, 100), dtype=float)
        self.current_file_path = None

        self.cmap_group = tk.StringVar(value="Perceptually Uniform Sequential")
        self.cmap_name = tk.StringVar(value="viridis")
        self.scale_mode = tk.StringVar(value="Linear")

        self.vmin = tk.DoubleVar(value=0.0)
        self.vmax = tk.DoubleVar(value=1.0)

        self.dragging = False
        self.dragging_vmin = False
        self.dragging_vmax = False
        self.last_y = None

        self._build_ui()
        self._autoscale()

    def _build_ui(self):
        controls = ttk.Frame(self.root, padding=8)
        controls.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(controls, text="Load 2D Array", command=self.load_file).pack(side=tk.LEFT, padx=4)

        ttk.Label(controls, text="Category").pack(side=tk.LEFT, padx=(12, 4))
        self.group_combo = ttk.Combobox(
            controls,
            textvariable=self.cmap_group,
            values=list(CMAP_GROUPS.keys()),
            state="readonly",
            width=34,
        )
        self.group_combo.pack(side=tk.LEFT, padx=4)
        self.group_combo.bind("<<ComboboxSelected>>", self._on_group_change)

        ttk.Label(controls, text="Colormap").pack(side=tk.LEFT, padx=(12, 4))
        self.cmap_combo = ttk.Combobox(
            controls,
            textvariable=self.cmap_name,
            values=CMAP_GROUPS[self.cmap_group.get()],
            state="readonly",
            width=22,
        )
        self.cmap_combo.pack(side=tk.LEFT, padx=4)
        self.cmap_combo.bind("<<ComboboxSelected>>", lambda _e: self._redraw())

        ttk.Label(controls, text="Scale").pack(side=tk.LEFT, padx=(12, 4))

        self.scale_combo = ttk.Combobox(
            controls,
            textvariable=self.scale_mode,
            values=["Linear", "Log"],
            state="readonly",
            width=10,
        )
        self.scale_combo.pack(side=tk.LEFT, padx=4)
        self.scale_combo.bind("<<ComboboxSelected>>", lambda _e: self._redraw())

        ttk.Button(controls, text="Autoscale", command=self._autoscale).pack(side=tk.LEFT, padx=8)
        ttk.Button(controls, text="Save JPEG", command=self.save_jpeg).pack(side=tk.LEFT, padx=4)

        self.status = tk.StringVar(value="")
        ttk.Label(controls, textvariable=self.status).pack(side=tk.LEFT, padx=12)

        plot_frame = ttk.Frame(self.root, padding=4)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig = plt.Figure(figsize=(8, 7), dpi=100)

        # Fixed axes positions keep the display size stable while values/colormap change.
        # This follows the reference idea: one image panel + one slim colorbar.
        self.ax = self.fig.add_axes([0.08, 0.08, 0.76, 0.84])
        self.cax = self.fig.add_axes([0.86, 0.08, 0.035, 0.84])

        self.im = self.ax.imshow(
            self.data,
            cmap=self.cmap_name.get(),
            norm=Normalize(vmin=0, vmax=1),
            interpolation="nearest",
            origin="upper",
            #aspect="equal",
            aspect="auto",
            resample=False,
        )
        self.cbar = self.fig.colorbar(self.im, cax=self.cax)

        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_frame_on(False)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()

        self.fig.canvas.mpl_connect("button_press_event", self._on_colorbar_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_colorbar_drag)
        self.fig.canvas.mpl_connect("button_release_event", self._on_colorbar_release)

    def load_file(self):
        path = filedialog.askopenfilename(
            title="Open 2D intensity array",
            filetypes=[
                ("Array files", "*.csv *.txt *.dat *.tsv"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        try:
            arr = self._read_2d_array(path)

            if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
                raise ValueError(f"Loaded shape {arr.shape}; expected a 2D numeric array.")

            self.data = arr.astype(float)
            self.current_file_path = Path(path)
            self._autoscale()

        except Exception as exc:
            messagebox.showerror("Load error", str(exc))

    def _read_2d_array(self, path):
        path = Path(path)

        attempts = [
            dict(sep=None, engine="python", header=None, comment="#"),
            dict(sep=r"\s+", engine="python", header=None, comment="#"),
            dict(sep="\t", engine="python", header=None, comment="#"),
            dict(sep=",", engine="python", header=None, comment="#"),
            dict(sep=";", engine="python", header=None, comment="#"),
        ]

        best = None
        best_count = -1

        for kwargs in attempts:
            try:
                df = pd.read_csv(path, **kwargs)
                numeric = df.apply(pd.to_numeric, errors="coerce")
                numeric = numeric.dropna(axis=0, how="all")
                numeric = numeric.dropna(axis=1, how="all")
                arr = numeric.to_numpy(dtype=float)
                count = int(np.isfinite(arr).sum())

                if count > best_count:
                    best = arr
                    best_count = count

            except Exception:
                pass

        if best is None or best_count <= 0:
            best = np.genfromtxt(path, comments="#", invalid_raise=False)

        arr = np.asarray(best, dtype=float)

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        valid_rows = ~np.all(~np.isfinite(arr), axis=1)
        valid_cols = ~np.all(~np.isfinite(arr), axis=0)
        arr = arr[valid_rows][:, valid_cols]

        if np.any(~np.isfinite(arr)):
            finite = arr[np.isfinite(arr)]
            if finite.size == 0:
                raise ValueError("No numeric values found.")
            arr = np.where(np.isfinite(arr), arr, np.nanmedian(finite))

        return arr

    def _autoscale(self):
        vmin = float(np.nanmin(self.data))
        vmax = float(np.nanmax(self.data))
        if vmin == vmax:
            vmax = vmin + 1.0

        self.vmin.set(vmin)
        self.vmax.set(vmax)
        self._redraw()

    def _superscript_int(self, n):
        table = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        return str(int(n)).translate(table)

    def _choose_multiplier_power(self, vmin, vmax):
        finite = np.asarray([vmin, vmax], dtype=float)
        finite = finite[np.isfinite(finite) & (finite != 0)]

        if finite.size == 0:
            return 0

        max_abs = float(np.max(np.abs(finite)))

        if max_abs < 1e3 and max_abs >= 1e-2:
            return 0

        power = int(np.floor(np.log10(max_abs) / 3) * 3)

        # Use engineering powers only: ..., -6, -3, 0, 3, 6, ...
        return power

    def _format_number(self, value):
        if abs(value) >= 100:
            return f"{value:.0f}"
        if abs(value) >= 10:
            return f"{value:.1f}".rstrip("0").rstrip(".")
        if abs(value) >= 1:
            return f"{value:.2f}".rstrip("0").rstrip(".")
        return f"{value:.3g}"

    def _set_colorbar_ticks_and_multiplier(self, cbar, vmin, vmax):
        """
        Exactly 5 major ticks and 2 minor ticks between each neighboring
        major tick. The multiplier, such as ×10³ or ×10⁶, is drawn manually
        above the colorbar so it cannot disappear.
        """
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            return

        # Clear previous multiplier title.
        cbar.ax.set_title("")

        if self.scale_mode.get() == "Log":
            vmin = max(float(vmin), 1e-300)
            vmax = max(float(vmax), vmin * 1.0001)

            major_ticks = np.logspace(np.log10(vmin), np.log10(vmax), 5)

            minor_ticks = []
            for lo, hi in zip(major_ticks[:-1], major_ticks[1:]):
                # 4 points means endpoints + 2 interior minor ticks.
                segment = np.logspace(np.log10(lo), np.log10(hi), 4)
                minor_ticks.extend(segment[1:-1])

        else:
            major_ticks = np.linspace(float(vmin), float(vmax), 5)

            minor_ticks = []
            for lo, hi in zip(major_ticks[:-1], major_ticks[1:]):
                # 4 points means endpoints + 2 interior minor ticks.
                segment = np.linspace(lo, hi, 4)
                minor_ticks.extend(segment[1:-1])

        cbar.ax.yaxis.set_major_locator(FixedLocator(major_ticks))
        cbar.ax.yaxis.set_minor_locator(FixedLocator(minor_ticks))

        power = self._choose_multiplier_power(vmin, vmax)
        scale = 10.0 ** power if power != 0 else 1.0

        labels = [
            self._format_number(tick / scale)
            for tick in major_ticks
        ]

        cbar.ax.set_yticklabels(labels)

        # Minor tick appearance.
        cbar.ax.tick_params(which="major", length=4, width=0.8)
        cbar.ax.tick_params(which="minor", length=2, width=0.6)

        # Hide Matplotlib's automatic offset text if present.
        cbar.ax.yaxis.get_offset_text().set_visible(False)

        if power != 0:
            # Use the colorbar axis title instead of manual free text.
            # This reliably appears above the colorbar in Tkinter and exports.
            multiplier = "×10" + self._superscript_int(power)
            cbar.ax.set_title(multiplier, fontsize=11, pad=8)
        else:
            cbar.ax.set_title("")

    def _format_colorbar(self, cbar, vmin=None, vmax=None):
        if vmin is None:
            vmin = self.vmin.get()
        if vmax is None:
            vmax = self.vmax.get()

        self._set_colorbar_ticks_and_multiplier(cbar, vmin, vmax)
        try:
            cbar.ax.figure.canvas.draw_idle()
        except Exception:
            pass

    def _redraw(self):
        shown = self.data
        rows, cols = shown.shape

        self.im.set_data(shown)
        self.im.set_extent((-0.5, cols - 0.5, rows - 0.5, -0.5))
        self.im.set_cmap(self.cmap_name.get())

        vmin = self.vmin.get()
        vmax = self.vmax.get()

        if self.scale_mode.get() == "Log":
            positive = shown[shown > 0]

            if positive.size == 0:
                vmin = 1e-12
                vmax = 1.0
            else:
                vmin = max(vmin, float(np.min(positive)))
                vmax = max(vmax, vmin * 1.0001)

            self.im.set_norm(
                LogNorm(vmin=vmin, vmax=vmax)
            )

        else:
            self.im.set_norm(
                Normalize(vmin=vmin, vmax=vmax)
            )

        # These limits are the important part: show the full array.
        self.ax.set_xlim(-0.5, cols - 0.5)
        self.ax.set_ylim(rows - 0.5, -0.5)

        # Keep true pixel geometry, but do not crop.
        self.ax.set_aspect("equal", adjustable="box")
        #self.ax.set_aspect("auto")

        self.cbar.update_normal(self.im)

        # Tick styling:
        # exactly 5 major ticks and 4 minor ticks between neighboring majors.
        self._format_colorbar(self.cbar, vmin, vmax)

        self.status.set(
            f"Displayed full array: {self.data.shape[0]} rows × {self.data.shape[1]} columns"
        )

        self.canvas.draw_idle()

    def _on_group_change(self, _event=None):
        group = self.cmap_group.get()
        values = CMAP_GROUPS[group]
        self.cmap_combo["values"] = values
        self.cmap_name.set(values[0])
        self._redraw()

    def _on_colorbar_press(self, event):
        if event.inaxes != self.cbar.ax or event.ydata is None:
            return

        self.dragging = True
        self.last_y = event.ydata

        mid = (self.vmin.get() + self.vmax.get()) / 2
        self.dragging_vmax = event.ydata > mid
        self.dragging_vmin = not self.dragging_vmax

    def _on_colorbar_drag(self, event):
        if not self.dragging or event.inaxes != self.cbar.ax:
            return
        if event.ydata is None or self.last_y is None:
            return

        vmin = self.vmin.get()
        vmax = self.vmax.get()
        span = max(vmax - vmin, 1e-12)
        step = 0.04 * span

        if event.ydata > self.last_y:
            if self.dragging_vmax:
                vmax -= step
            else:
                vmin -= step
        elif event.ydata < self.last_y:
            if self.dragging_vmax:
                vmax += step
            else:
                vmin += step

        if vmax <= vmin:
            return

        self.vmin.set(vmin)
        self.vmax.set(vmax)
        self.last_y = event.ydata
        self._redraw()

    def _on_colorbar_release(self, _event):
        self.dragging = False
        self.dragging_vmin = False
        self.dragging_vmax = False
        self.last_y = None

    def save_jpeg(self):
        if self.current_file_path is None:
            messagebox.showinfo("No source file", "Load an array file first.")
            return

        timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
        path = self.current_file_path.with_name(
            f"{self.current_file_path.stem}_colormap_{timestamp}.jpg"
        )

        if path.exists():
            overwrite = messagebox.askyesno(
                "Overwrite file?",
                f"{path.name} already exists.\n\nOverwrite it?"
            )
            if not overwrite:
                return

        try:
            # Standard single-column publication width: about 3.5 inch.
            # Add extra width for colorbar, matching the reference style.
            fig = plt.figure(figsize=(4.0, 3.5), dpi=300)

            spec = gridspec.GridSpec(
                1,
                2,
                width_ratios=[3.5, 0.15],
                wspace=0.02,
            )
            ax = fig.add_subplot(spec[0])
            cax = fig.add_subplot(spec[1])

            shown = self.data
            rows, cols = shown.shape

            if self.scale_mode.get() == "Log":
                positive = shown[shown > 0]

                if positive.size == 0:
                    norm = LogNorm(vmin=1e-12, vmax=1.0)
                else:
                    export_vmin = max(self.vmin.get(), float(np.min(positive)))
                    export_vmax = max(self.vmax.get(), export_vmin * 1.0001)
                    norm = LogNorm(
                        vmin=export_vmin,
                        vmax=export_vmax
                    )
            else:
                norm = Normalize(
                    vmin=self.vmin.get(),
                    vmax=self.vmax.get()
                )

            im = ax.imshow(
                shown,
                cmap=self.cmap_name.get(),
                norm=norm,
                interpolation="nearest",
                origin="upper",
                #aspect="equal",
                aspect="auto",
                resample=False,
            )

            ax.set_xlim(-0.5, cols - 0.5)
            ax.set_ylim(rows - 0.5, -0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)

            cbar = fig.colorbar(im, cax=cax)

            self._format_colorbar(
                cbar,
                float(im.norm.vmin),
                float(im.norm.vmax)
            )
            cax.set_xticks([])

            fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)

            messagebox.showinfo("Saved", f"Saved:\n{path}")

        except Exception as exc:
            messagebox.showerror("Save error", str(exc))


if __name__ == "__main__":
    root = tk.Tk()
    app = IntensityColormapGUI(root)
    root.mainloop()
