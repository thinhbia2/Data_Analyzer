import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from datetime import datetime
from scipy.ndimage import zoom
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)

from matplotlib.colors import Normalize, LogNorm
from matplotlib.ticker import FixedLocator


# ============================================================
# COLORMAP GROUPS
# ============================================================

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


# ============================================================
# MAIN GUI
# ============================================================

class SpectrumHeatmapViewer:

    def __init__(self, root):

        self.root = root

        if isinstance(self.root, tk.Tk):
            self.root.title("Spectrum Heatmap Viewer")
            self.root.geometry("1400x900")

        self.df = None
        self.current_file_path = None

        self.data = np.zeros((10, 10))

        self.dragging = False
        self.dragging_vmin = False
        self.dragging_vmax = False
        self.last_y = None

        self._build_variables()
        self._build_ui()

    # ========================================================
    # VARIABLES
    # ========================================================

    def _build_variables(self):

        self.cmap_group = tk.StringVar(value="Perceptually Uniform Sequential")
        self.cmap_name = tk.StringVar(value="viridis")
        self.scale_mode = tk.StringVar(value="Linear")
        self.interpolation_var = tk.StringVar(value="nearest")
        self.aspect_var = tk.StringVar(value="auto")
        self.origin_var = tk.StringVar(value="lower")
        self.transpose_var = tk.BooleanVar(value=False)
        self.show_y_labels_var = tk.BooleanVar(value=False)
        self.vmin = tk.DoubleVar(value=0.0)
        self.vmax = tk.DoubleVar(value=1.0)
        self.y_axis_label_var = tk.StringVar(value="Spectrum Index")
        self.y_axis_min_var = tk.StringVar(value="0")
        self.y_axis_max_var = tk.StringVar(value="100")
        self.figure_preset_var = tk.StringVar(value="2-column")
        self.figure_width_var = tk.StringVar(value="7.2")
        self.figure_height_var = tk.StringVar(value="4.8")
        self.figure_dpi_var = tk.StringVar(value="600")
        self.render_x_scale_var = tk.StringVar(value="1.0")
        self.render_y_scale_var  = tk.StringVar(value="1.0")

    # ========================================================
    # UI
    # ========================================================

    def _build_ui(self):

        outer = ttk.Frame(self.root, padding=8)
        outer.pack(fill="both", expand=True)

        controls = ttk.Frame(outer, padding=8)
        controls.pack(side=tk.LEFT, fill=tk.Y)

        self.plot_frame = ttk.Frame(outer)
        self.plot_frame.pack(side=tk.LEFT, fill="both", expand=True)

        # ====================================================
        # DATA
        # ====================================================

        file_box = ttk.LabelFrame(controls, text="Data", padding=8)
        file_box.pack(fill="x", pady=4)
        file_box.columnconfigure(1, weight=1)

        ttk.Button(file_box,text="Load CSV",command=self.load_csv).grid(row=0,column=0,sticky="ew",padx=(0, 6),)
        self.file_label = ttk.Label(file_box,text="No file loaded",wraplength=220,)
        self.file_label.grid(row=0,column=1,sticky="w",)

        ttk.Checkbutton(
            file_box,
            text="Transpose",
            variable=self.transpose_var,
            command=self._redraw,
        ).grid(row=1,column=0,sticky="w",pady=(6, 0),)

        ttk.Checkbutton(
            file_box,
            text="Show Y labels",
            variable=self.show_y_labels_var,
            command=self._redraw,
        ).grid(row=1,column=1,sticky="w",pady=(6, 0),)

        # ====================================================
        # COLORMAP
        # ====================================================

        cmap_box = ttk.LabelFrame(controls,text="Colormap",padding=8)
        cmap_box.pack(fill="x", pady=4)
        cmap_box.columnconfigure(1, weight=1)

        ttk.Label(cmap_box,text="Scheme").grid(row=0,column=0,sticky="w",padx=(0, 6),pady=2,)
        self.group_combo = ttk.Combobox(cmap_box,textvariable=self.cmap_group,values=list(CMAP_GROUPS.keys()),state="readonly",)
        self.group_combo.grid(row=0,column=1,sticky="ew",pady=2,)
        self.group_combo.bind("<<ComboboxSelected>>",self._on_group_change)

        ttk.Label(cmap_box,text="Colormap").grid(row=1,column=0,sticky="w",padx=(0, 6),pady=2,)
        self.cmap_combo = ttk.Combobox(cmap_box,textvariable=self.cmap_name,values=CMAP_GROUPS[self.cmap_group.get()],state="readonly",)
        self.cmap_combo.grid(row=1,column=1,sticky="ew",pady=2,)
        self.cmap_combo.bind("<<ComboboxSelected>>",lambda e: self._redraw())

        ttk.Label(cmap_box,text="Scale").grid(row=2,column=0,sticky="w",padx=(0, 6),pady=2,)
        self.scale_combo = ttk.Combobox(cmap_box,textvariable=self.scale_mode,values=["Linear", "Log"],state="readonly",)
        self.scale_combo.grid(row=2,column=1,sticky="ew",pady=2,)
        self.scale_combo.bind("<<ComboboxSelected>>",lambda e: self._redraw())

        ttk.Label(cmap_box,text="vmin").grid(row=3,column=0,sticky="w",padx=(0, 6),pady=2,)
        vmin_entry = ttk.Entry(cmap_box,textvariable=self.vmin)
        vmin_entry.grid(row=3,column=1,sticky="ew",pady=2,)
        vmin_entry.bind("<Return>",lambda e: self._redraw())

        ttk.Label(cmap_box,text="vmax").grid(row=4,column=0,sticky="w",padx=(0, 6),pady=2,)
        vmax_entry = ttk.Entry(cmap_box,textvariable=self.vmax)
        vmax_entry.grid(row=4,column=1,sticky="ew",pady=2,)
        vmax_entry.bind("<Return>",lambda e: self._redraw())

        ttk.Button(cmap_box,text="Autoscale",command=self._autoscale,).grid(row=5,column=0,columnspan=2,sticky="ew",pady=(6, 0),)

        # ====================================================
        # DISPLAY
        # ====================================================

        display_box = ttk.LabelFrame(controls,text="Display",padding=8)
        display_box.pack(fill="x", pady=4)
        display_box.columnconfigure(1, weight=1)

        ttk.Label(display_box,text="Interpolation").grid(row=0,column=0,sticky="w",padx=(0, 6),pady=2,)
        interp_combo = ttk.Combobox(
            display_box,
            textvariable=self.interpolation_var,
            values=[
                "nearest",
                "bilinear",
                "bicubic",
                "gaussian",
            ],
            state="readonly",
        )
        interp_combo.grid(row=0,column=1,sticky="ew",pady=2,)
        interp_combo.bind("<<ComboboxSelected>>",lambda e: self._redraw())

        ttk.Label(display_box,text="Aspect").grid(row=1,column=0,sticky="w",padx=(0, 6),pady=2,)
        aspect_combo = ttk.Combobox(
            display_box,
            textvariable=self.aspect_var,
            values=[
                "auto",
                "equal",
            ],
            state="readonly",
        )
        aspect_combo.grid(row=1,column=1,sticky="ew",pady=2,)
        aspect_combo.bind("<<ComboboxSelected>>",lambda e: self._redraw())

        ttk.Label(display_box,text="Origin").grid(row=2,column=0,sticky="w",padx=(0, 6),pady=2,)
        origin_combo = ttk.Combobox(
            display_box,
            textvariable=self.origin_var,
            values=[
                "lower",
                "upper",
            ],
            state="readonly",
        )
        origin_combo.grid(row=2,column=1,sticky="ew",pady=2,)
        origin_combo.bind("<<ComboboxSelected>>",lambda e: self._redraw())

        ttk.Label(display_box,text="Render X scale").grid(row=3,column=0,sticky="w",padx=(0, 6),pady=2,)
        render_x_entry = ttk.Entry(display_box,textvariable=self.render_x_scale_var)
        render_x_entry.grid(row=3,column=1,sticky="ew",pady=2,)
        render_x_entry.bind("<Return>",lambda e: self._redraw())

        ttk.Label(display_box,text="Render Y scale").grid(row=4,column=0,sticky="w",padx=(0, 6),pady=2,)
        render_y_entry = ttk.Entry(display_box,textvariable=self.render_y_scale_var)
        render_y_entry.grid(row=4,column=1,sticky="ew",pady=2,)
        render_y_entry.bind("<Return>",lambda e: self._redraw())

        ttk.Label(display_box,text="Index axis label").grid(row=5,column=0,sticky="w",padx=(0, 6),pady=2,)
        y_label_entry = ttk.Entry(display_box,textvariable=self.y_axis_label_var)
        y_label_entry.grid(row=5,column=1,sticky="ew",pady=2,)

        ttk.Label(display_box,text="Index Min").grid(row=6,column=0,sticky="w",padx=(0, 6),pady=2,)
        ymin_entry = ttk.Entry(display_box,textvariable=self.y_axis_min_var)
        ymin_entry.grid(row=6,column=1,sticky="ew",pady=2,)
        ymin_entry.bind("<Return>",lambda e: self._redraw())

        ttk.Label(display_box,text="Index Max").grid(row=7,column=0,sticky="w",padx=(0, 6),pady=2,)
        ymax_entry = ttk.Entry(display_box,textvariable=self.y_axis_max_var)
        ymax_entry.grid(row=7,column=1,sticky="ew",pady=2,)
        ymax_entry.bind("<Return>",lambda e: self._redraw())

        # ====================================================
        # EXPORT
        # ====================================================

        export_box = ttk.LabelFrame(controls,text="Export",padding=8)
        export_box.pack(fill="x", pady=4)
        export_box.columnconfigure(1, weight=1)

        ttk.Label(export_box, text="Preset").grid(row=0,column=0,sticky="w",padx=(0, 6),pady=2,)
        preset_combo = ttk.Combobox(
            export_box,
            textvariable=self.figure_preset_var,
            values=[
                "1-column",
                "2-column",
                "custom",
            ],
            state="readonly",
        )
        preset_combo.grid(row=0,column=1,sticky="ew",pady=2,)
        preset_combo.bind("<<ComboboxSelected>>",self._on_preset_change)

        ttk.Label(export_box, text="Width (inch)").grid(row=1,column=0,sticky="w",padx=(0, 6),pady=2,)
        width_entry = ttk.Entry(export_box,textvariable=self.figure_width_var)
        width_entry.grid(row=1,column=1,sticky="ew",pady=2,)

        ttk.Label(export_box, text="Height (inch)").grid(row=2,column=0,sticky="w",padx=(0, 6),pady=2,)
        height_entry = ttk.Entry(export_box,textvariable=self.figure_height_var)
        height_entry.grid(row=2,column=1,sticky="ew",pady=2,)

        ttk.Label(export_box, text="DPI").grid(row=3,column=0,sticky="w",padx=(0, 6),pady=2,)
        ttk.Entry(export_box,textvariable=self.figure_dpi_var).grid(row=3,column=1,sticky="ew",pady=2,)

        # ====================================================
        # ACTIONS
        # ====================================================

        action_box = ttk.Frame(controls)
        action_box.pack(fill="x", pady=8)

        ttk.Button(action_box,text="Plot / Refresh",command=self._redraw,).pack(fill="x", pady=2)

        ttk.Button(action_box,text="Save PNG",command=self.save_png,).pack(fill="x", pady=2)
        self.status = tk.StringVar(value="Load a CSV file.")

        ttk.Label(controls,textvariable=self.status,wraplength=260,).pack(fill="x", pady=8)

        self._create_figure()
        # ====================================================
        # COLORBAR INTERACTION
        # ====================================================

        self.fig.canvas.mpl_connect("button_press_event",self._on_colorbar_press)
        self.fig.canvas.mpl_connect("motion_notify_event",self._on_colorbar_drag)
        self.fig.canvas.mpl_connect("button_release_event",self._on_colorbar_release)

    def _create_figure(self):
        if hasattr(self, "canvas"):
            self.canvas.get_tk_widget().destroy()

        if hasattr(self, "toolbar"):
            self.toolbar.destroy()

        try:
            width = float(self.figure_width_var.get())
        except Exception:
            width = 7.2

        try:
            height = float(self.figure_height_var.get())
        except Exception:
            height = 4.8

        self.fig = plt.Figure(figsize=(width, height),dpi=int(self.figure_dpi_var.get()),)
        if width < 3:
            self.label_size = 10
            self.tick_size = 8

        else:

            self.label_size = 16
            self.tick_size = 12
        left = 0.18
        bottom = 0.16
        right = 0.82
        top = 0.92

        cbar_left = 0.86
        cbar_width = 0.035

        # Small figures need larger margins
        if width < 3:
            left = 0.28
            bottom = 0.22
            right = 0.78
            cbar_left = 0.82
            cbar_width = 0.05

        self.ax = self.fig.add_axes([left,bottom,right - left,top - bottom,])
        self.cax = self.fig.add_axes([cbar_left,bottom,cbar_width,top - bottom,])

        self.canvas = FigureCanvasTkAgg(self.fig,master=self.plot_frame)
        self.canvas.get_tk_widget().pack( side=tk.TOP,anchor="center",pady=10,)
        
        #self.canvas = FigureCanvasTkAgg(self.fig,master=self.plot_frame)
        #widget = self.canvas.get_tk_widget()
        #preview_scale = 0.22
        #dpi = int(self.figure_dpi_var.get())
        #
        #display_width = int(width * dpi * preview_scale)
        #display_height = int(height * dpi * preview_scale)
        #widget.config(width=display_width,height=display_height,)
        #widget.pack(side=tk.TOP,anchor="center",pady=10,)
        #self.toolbar = NavigationToolbar2Tk(self.canvas,self.plot_frame)
        #
        #self.toolbar.update()
        #self.fig.canvas.mpl_connect("button_press_event",self._on_colorbar_press)
        #self.fig.canvas.mpl_connect("motion_notify_event",self._on_colorbar_drag)
        #self.fig.canvas.mpl_connect("button_release_event",self._on_colorbar_release)

    def _on_preset_change(self, _event=None):
        preset = self.figure_preset_var.get()
        if preset == "1-column":
            self.figure_width_var.set("3.5")
            self.figure_height_var.set("2.8")
        elif preset == "2-column":
            self.figure_width_var.set("7.2")
            self.figure_height_var.set("4.8")
        self._redraw()

    # ========================================================
    # LOAD CSV
    # ========================================================

    def load_csv(self):
        path = filedialog.askopenfilename(
            title="Open CSV",
            filetypes=[
                ("CSV files", "*.csv"),
                ("All files", "*.*"),
            ],
        )

        if not path:
            return

        try:
            df = pd.read_csv(path)

            if df.shape[1] < 2:
                raise ValueError(
                    "CSV must contain at least 2 columns."
                )

            self.df = df
            self.current_file_path = Path(path)
            self.file_label.config(text=self.current_file_path.name)
            self._autoscale()
            self._redraw()

        except Exception as exc:
            messagebox.showerror(
                "Load error",
                str(exc)
            )

    # ========================================================
    # PREPARE DATA
    # ========================================================

    def _prepare_data(self):
        x_values  = self.df.iloc[:, 0].to_numpy(dtype=float)
        y_labels  = list(self.df.columns[1:])
        z = self.df.iloc[:, 1:].to_numpy(dtype=float).T

        # Ensure bias axis is ascending
        sort_idx = np.argsort(x_values)

        if not np.all(sort_idx == np.arange(len(x_values))):
            x_values = x_values[sort_idx]
            z = z[:, sort_idx]

        try:
            render_x_scale = float(self.render_x_scale_var.get())
        except Exception:
            render_x_scale = 1.0
        try:
            render_y_scale = float(self.render_y_scale_var.get())
        except Exception:
            render_y_scale = 1.0
        render_x_scale = max(render_x_scale, 0.05)
        render_y_scale = max(render_y_scale, 0.05)

        z_display = zoom(z,(render_y_scale,render_x_scale),order=1)

        try:
            y_min = float(self.y_axis_min_var.get())
        except Exception:
            y_min = 0.0

        try:
            y_max = float(self.y_axis_max_var.get())
        except Exception:
            y_max = len(y_labels) - 1

        scaled_y_max = y_max
        y_positions = np.linspace(y_min, scaled_y_max, len(y_labels))

        if not self.transpose_var.get():
            return {
                "z": z_display,
                "x_extent": [x_values.min(),x_values.max(),],
                "y_extent": [y_min,scaled_y_max,],
                "x_label": self.df.columns[0],
                "y_label": self.y_axis_label_var.get(),
                "y_ticks": y_positions,
                "y_ticklabels": [f"{v:.3g}" for v in y_positions],
            }
            
        z_display = z_display.T
        return {
            "z": z_display,
            "x_extent": [y_min,scaled_y_max,],
            "y_extent": [x_values.min(),x_values.max(),],
            "x_label": self.y_axis_label_var.get(),
            "y_label": self.df.columns[0],
            "y_ticks": x_values,
            "y_ticklabels": [f"{v:.3g}" for v in x_values],
        }
    # ========================================================
    # AUTOSCALE
    # ========================================================

    def _autoscale(self):

        if self.df is None:
            return

        prepared = self._prepare_data()
        z = prepared["z"]
        vmin = float(np.nanmin(z))
        vmax = float(np.nanmax(z))

        if vmin == vmax:
            vmax = vmin + 1.0

        self.vmin.set(vmin)
        self.vmax.set(vmax)

    # ========================================================
    # COLORBAR FORMATTING
    # ========================================================

    def _set_colorbar_ticks(self, cbar, vmin, vmax):
        major_ticks = np.linspace(vmin, vmax, 5)
        minor_ticks = []

        for lo, hi in zip(
            major_ticks[:-1],
            major_ticks[1:]
        ):

            segment = np.linspace(lo, hi, 4)
            minor_ticks.extend(segment[1:-1])

        cbar.ax.yaxis.set_major_locator(
            FixedLocator(major_ticks)
        )
        cbar.ax.yaxis.set_minor_locator(
            FixedLocator(minor_ticks)
        )

    # ========================================================
    # REDRAW
    # ========================================================

    def _redraw(self):
        if self.df is None:
            return

        try:
            prepared  = self._prepare_data()
            z = prepared["z"]
            self._create_figure()
            try:
                width = float(self.figure_width_var.get())
            except Exception:
                width = 7.2

            try:
                height = float(self.figure_height_var.get())
            except Exception:
                height = 4.8

            cmap = self.cmap_name.get()
            vmin = self.vmin.get()
            vmax = self.vmax.get()

            if self.scale_mode.get() == "Log":
                positive = z[z > 0]

                if positive.size == 0:
                    vmin = 1e-12
                    vmax = 1.0
                else:
                    vmin = max(vmin, float(np.min(positive)))
                    vmax = max(vmax, vmin * 1.0001)

                norm = LogNorm(vmin=vmin, vmax=vmax)

            else:
                norm = Normalize(vmin=vmin, vmax=vmax)

            rows, cols = z.shape

            #if not self.transpose_var.get():
            #    extent = [prepared["x_extent"][0],prepared["x_extent"][1],0,rows - 1,]
            #
            #else:
            #    extent =  [
            #        prepared["x_extent"][0],
            #        prepared["x_extent"][1],
            #        prepared["y_extent"][0],
            #        prepared["y_extent"][1],
            #    ]

            extent =  [
                prepared["x_extent"][0],
                prepared["x_extent"][1],
                prepared["y_extent"][0],
                prepared["y_extent"][1],
            ]

            self.im = self.ax.imshow(
                z,
                cmap=cmap,
                norm=norm,
                interpolation=self.interpolation_var.get(),
                aspect=self.aspect_var.get(),
                origin=self.origin_var.get(),
                extent=extent,
            )
            self.cbar = self.fig.colorbar(self.im,cax=self.cax)
            self._set_colorbar_ticks(self.cbar,vmin,vmax)

            # =================================================
            # AXES LABELS
            # =================================================

            self.ax.set_xlabel(prepared["x_label"],fontsize=self.label_size)
            self.ax.set_ylabel(prepared["y_label"],fontsize=self.label_size)
            self.ax.tick_params(labelsize=self.tick_size)
            self.cbar.ax.tick_params(labelsize=self.tick_size)

            # =================================================
            # TICKS
            # =================================================

            if self.show_y_labels_var.get():   
                # --------------------------------------------
                # NORMAL MODE
                # -------------------------------------------- 
                if not self.transpose_var.get():
                    self.ax.set_yticks(prepared["y_ticks"])
                    self.ax.set_yticklabels(prepared["y_ticklabels"])
                # --------------------------------------------
                # TRANSPOSE MODE
                # --------------------------------------------
                else:
                    # Sparse ticks to avoid clutter
                    n_ticks = min(10, len(prepared["y_ticks"]))
                    indices = np.linspace(
                        0,
                        len(prepared["y_ticks"]) - 1,
                        n_ticks,
                        dtype=int
                    )
                    tick_values = [
                        prepared["y_ticks"][i]
                        for i in indices
                    ]

                    tick_labels = [
                        prepared["y_ticklabels"][i]
                        for i in indices
                    ]

                    self.ax.set_yticks(tick_values)
                    self.ax.set_yticklabels(tick_labels)
                
            self.status.set(
                f"Displayed heatmap: "
                f"{rows} × {cols}"
            )

            self.canvas.draw_idle()

        except Exception as exc:

            messagebox.showerror(
                "Plot error",
                str(exc)
            )
    
    # ========================================================
    # GROUP CHANGE
    # ========================================================

    def _on_group_change(self, _event=None):
        group = self.cmap_group.get()
        values = CMAP_GROUPS[group]
        self.cmap_combo["values"] = values
        self.cmap_name.set(values[0])
        self._redraw()

    # ========================================================
    # COLORBAR INTERACTION
    # ========================================================

    def _on_colorbar_press(self, event):
        if event.inaxes != self.cbar.ax:
            return

        if event.ydata is None:
            return

        self.dragging = True
        self.last_y = event.ydata
        mid = (self.vmin.get() + self.vmax.get()) / 2
        self.dragging_vmax = (event.ydata > mid)
        self.dragging_vmin = (not self.dragging_vmax)

    def _on_colorbar_drag(self, event):
        if not self.dragging:
            return

        if event.inaxes != self.cbar.ax:
            return

        if event.ydata is None:
            return

        if self.last_y is None:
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

    # ========================================================
    # SAVE
    # ========================================================

    def save_png(self):
        if self.current_file_path is None:
            return

        timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
        out = self.current_file_path.with_name(f"{self.current_file_path.stem}_heatmap_{timestamp}.png")

        try:
            width = float(self.figure_width_var.get())
            height = float(self.figure_height_var.get())
            dpi = int(self.figure_dpi_var.get())

            # ------------------------------------------------
            # CREATE EXPORT FIGURE
            # ------------------------------------------------

            fig = plt.figure(figsize=(width, height),dpi=dpi,)
            ax = fig.add_axes([0.10, 0.12, 0.76, 0.82])
            cax = fig.add_axes([0.88, 0.12, 0.03, 0.82])

            prepared = self._prepare_data()
            z = prepared["z"]

            vmin = self.vmin.get()
            vmax = self.vmax.get()

            if self.scale_mode.get() == "Log":
                positive = z[z > 0]

                if positive.size == 0:
                    vmin = 1e-12
                    vmax = 1.0
                else:
                    vmin = max(vmin, float(np.min(positive)))
                    vmax = max(vmax,vmin * 1.0001)

                norm = LogNorm(vmin=vmin,vmax=vmax)
            else:
                norm = Normalize(vmin=vmin,vmax=vmax)

            extent = [
                prepared["x_extent"][0],
                prepared["x_extent"][1],
                prepared["y_extent"][0],
                prepared["y_extent"][1],
            ]

            im = ax.imshow(
                z,
                cmap=self.cmap_name.get(),
                norm=norm,
                interpolation=self.interpolation_var.get(),
                aspect=self.aspect_var.get(),
                origin=self.origin_var.get(),
                extent=extent,
            )

            cbar = fig.colorbar(im,cax=cax)

            self._set_colorbar_ticks(cbar,vmin,vmax)
            ax.set_xlabel(prepared["x_label"])
            ax.set_ylabel(prepared["y_label"])
            #ax.set_title(self.current_file_path.stem)
            fig.savefig(out, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            messagebox.showinfo("Saved",f"Saved:\n{out}")

        except Exception as exc:
            messagebox.showerror("Save error",str(exc))


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()
    style = ttk.Style()

    try:
        style.theme_use("clam")
    except Exception:
        pass

    app = SpectrumHeatmapViewer(root)
    root.mainloop()