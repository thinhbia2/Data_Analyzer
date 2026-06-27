import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from gui_utils import ScrollableFrame
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


class CSVPlotStackerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        if isinstance(self.root, tk.Tk):
            self.root.title("CSV Plot Stacker")
            self.root.geometry("1400x850")
            self.root.minsize(1000, 650)

        self.dataframes: Dict[str, pd.DataFrame] = {}
        self.file_order: List[str] = []
        self.column_selections: Dict[str, tk.StringVar] = {}

        self.x_column = tk.StringVar()

        self.y_scale = tk.StringVar(value="linear")
        self.norm_method = tk.StringVar(value="none")
        self.stack_spacing = tk.DoubleVar(value=0.0)

        self.figure = Figure(figsize=(10, 7), dpi=100)

        self.file_listbox: tk.Listbox
        self.x_combo: ttk.Combobox
        self.y_combo: ttk.Combobox
        self.canvas: FigureCanvasTkAgg

        self._build_ui()

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        scroll_controls = ScrollableFrame(outer, width=340)
        scroll_controls.pack(side=tk.LEFT, fill=tk.Y)

        controls = ttk.Frame(scroll_controls.inner, padding=10)
        controls.pack(fill="both", expand=True)

        plot_area = ttk.Frame(outer, padding=5)
        plot_area.pack(side=tk.LEFT, fill="both", expand=True)

        top_row = ttk.Frame(controls)
        top_row.pack(fill="x", pady=(0, 0))
        ttk.Button(top_row, text="Load CSV", command=self.load_csv_files).pack(side=tk.LEFT)

        self.file_listbox = tk.Listbox(controls, height=10, exportselection=False)
        self.file_listbox.pack(fill="x", pady=(0, 0))
        self.file_listbox.bind("<<ListboxSelect>>", self._on_file_select)        

        btn_row1 = ttk.Frame(controls)
        btn_row1.pack(fill="x", pady=0)
        ttk.Button(btn_row1, text="Remove selected", command=self.remove_selected_file).pack(side=tk.LEFT, expand=True, fill="x", padx=(0, 2))
        ttk.Button(btn_row1, text="Clear all", command=self.clear_all).pack(side=tk.LEFT, expand=True, fill="x", padx=(2, 0))

        btn_row2 = ttk.Frame(controls)
        btn_row2.pack(fill="x", pady=(0, 0))
        ttk.Button(btn_row2, text="Plot/Update", command=self.plot_data).pack(side=tk.LEFT, expand=True, fill="x", padx=(0, 2))
        ttk.Button(btn_row2, text="Save figure", command=self.save_figure).pack(side=tk.LEFT, expand=True, fill="x", padx=(2, 0))

        ttk.Separator(controls, orient="horizontal").pack(fill="x", pady=2)

        x_row = ttk.Frame(controls)
        x_row.pack(fill="x", pady=0)
        ttk.Label(x_row, text="Shared X column", width=16).pack(side=tk.LEFT)
        self.x_combo = ttk.Combobox(x_row, textvariable=self.x_column, state="readonly")
        self.x_combo.pack(side=tk.LEFT, fill="x", expand=True)

        y_row = ttk.Frame(controls)
        y_row.pack(fill="x", pady=1)
        ttk.Label(y_row, text="Y column", width=16).pack(side=tk.LEFT)
        self.y_combo = ttk.Combobox(y_row, state="readonly")
        self.y_combo.pack(side=tk.LEFT, fill="x", expand=True)
        self.y_combo.bind("<<ComboboxSelected>>", self._update_selected_y_column)

        ys_row = ttk.Frame(controls)
        ys_row.pack(fill="x", pady=1)
        ttk.Label(ys_row, text="Y scale", width=16).pack(side=tk.LEFT)
        ttk.Combobox(
            ys_row,
            textvariable=self.y_scale,
            values=["linear", "log"],
            state="readonly"
        ).pack(side=tk.LEFT, fill="x", expand=True)

        norm_row = ttk.Frame(controls)
        norm_row.pack(fill="x", pady=1)
        ttk.Label(norm_row, text="Normalization", width=16).pack(side=tk.LEFT)
        ttk.Combobox(
            norm_row,
            textvariable=self.norm_method,
            values=["none", "min-max", "area"],
            state="readonly"
        ).pack(side=tk.LEFT, fill="x", expand=True)

        space_row = ttk.Frame(controls)
        space_row.pack(fill="x", pady=1)
        ttk.Label(space_row, text="Stack spacing", width=16).pack(side=tk.LEFT)
        ttk.Entry(space_row, textvariable=self.stack_spacing).pack(side=tk.LEFT, fill="x", expand=True)

        canvas_frame = ttk.Frame(plot_area)
        canvas_frame.pack(fill="both", expand=True)

        self.canvas = FigureCanvasTkAgg(self.figure, master=canvas_frame)
        self.canvas.draw()

        canvas_widget = self.canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True)

        toolbar_frame = ttk.Frame(plot_area)
        toolbar_frame.pack(fill="x", side=tk.BOTTOM)
        NavigationToolbar2Tk(self.canvas, toolbar_frame)


    def load_csv_files(self) -> None:
        filepaths = filedialog.askopenfilenames(
            title="Select CSV files",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not filepaths:
            return

        added_any = False
        for filepath in filepaths:
            path = str(Path(filepath).resolve())
            if path in self.dataframes:
                continue

            try:
                df = pd.read_csv(path)
            except Exception as exc:
                messagebox.showerror("Load error", f"Could not read:\n{path}\n\n{exc}")
                continue

            if df.empty:
                messagebox.showwarning("Empty file", f"Skipped empty file:\n{path}")
                continue

            self.dataframes[path] = df
            self.file_order.append(path)

            #numeric_candidates = self._numeric_columns(df)
            #default_y = numeric_candidates[0] if numeric_candidates else df.columns[0]
            if len(df.columns) > 1:
                default_y = df.columns[1]
            else:
                default_y = df.columns[0]
            self.column_selections[path] = tk.StringVar(value=default_y)
            added_any = True

        if not added_any:
            return

        self._refresh_file_list()
        self._refresh_x_column_options()

        if self.file_order:
            self.file_listbox.selection_clear(0, tk.END)
            self.file_listbox.selection_set(0)
            self._on_file_select(None)

    def remove_selected_file(self) -> None:
        idx = self._selected_index()
        if idx is None:
            messagebox.showinfo("No selection", "Select a file to remove.")
            return

        path = self.file_order.pop(idx)
        self.dataframes.pop(path, None)
        self.column_selections.pop(path, None)

        self._refresh_file_list()
        self._refresh_x_column_options()

        if self.file_order:
            new_idx = min(idx, len(self.file_order) - 1)
            self.file_listbox.selection_clear(0, tk.END)
            self.file_listbox.selection_set(new_idx)
            self._on_file_select(None)
        else:
            self.y_combo["values"] = []
            self.y_combo.set("")

        self.figure.clear()
        self.canvas.draw_idle()

    def clear_all(self) -> None:
        self.dataframes.clear()
        self.file_order.clear()
        self.column_selections.clear()

        self.file_listbox.delete(0, tk.END)
        self.x_combo["values"] = []
        self.x_column.set("")
        self.y_combo["values"] = []
        self.y_combo.set("")

        self.figure.clear()
        self.canvas.draw_idle()

    def save_figure(self) -> None:
        if not self.figure.axes:
            messagebox.showinfo("Nothing to save", "Create a plot first.")
            return

        filepath = filedialog.asksaveasfilename(
            title="Save figure",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("PDF document", "*.pdf"), ("SVG image", "*.svg")],
        )
        if not filepath:
            return

        try:
            self.figure.savefig(filepath, bbox_inches="tight")
            messagebox.showinfo("Saved", f"Figure saved to:\n{filepath}")
        except Exception as exc:
            messagebox.showerror("Save error", str(exc))

    def plot_data(self) -> None:
        if not self.file_order:
            messagebox.showinfo("No files", "Load at least one CSV file.")
            return

        x_col = self.x_column.get().strip()
        if not x_col:
            messagebox.showinfo("Missing X column", "Select an X column.")
            return

        self.figure.clear()
        ax = self.figure.add_subplot(111)

        cumulative_offset = 0.0
        gap_ratio = self.stack_spacing.get()
        plotted_count = 0
        last_y_label = "Intensity (a.u.)"

        for path in self.file_order:
            df = self.dataframes[path]

            if x_col not in df.columns:
                continue

            # All numeric columns except X are treated as intensity columns
            y_columns = [
                col for col in df.columns
                if col != x_col and pd.api.types.is_numeric_dtype(df[col])
            ]

            if not y_columns:
                continue

            for j, y_col in enumerate(y_columns):
                local_df = df[[x_col, y_col]].dropna().copy()

                if local_df[x_col].dtype == object:
                    try:
                        local_df[x_col] = pd.to_datetime(local_df[x_col], errors="raise")
                    except Exception:
                        pass

                # Preserve CSV order; do not sort
                local_df[y_col] = pd.to_numeric(local_df[y_col], errors="coerce")
                local_df = local_df.dropna(subset=[y_col])

                if local_df.empty:
                    continue

                y = local_df[y_col].to_numpy(dtype=float)

                if self.norm_method.get() == "min-max":
                    ymin, ymax = y.min(), y.max()
                    if ymax > ymin:
                        y = (y - ymin) / (ymax - ymin)

                elif self.norm_method.get() == "area":
                    area = abs(y).sum()
                    if area != 0:
                        y = y / area

                y_min = float(y.min())
                y_max = float(y.max())
                y_range = y_max - y_min
                y_shifted = y + cumulative_offset
                gap = y_range * gap_ratio
                marker = None

                # Figure label: file name + spectrum index only
                label = f"{Path(path).name} : {j + 1}"

                ax.plot(local_df[x_col], y_shifted, marker=marker, label=label)

                cumulative_offset +=  gap
                plotted_count += 1
                # Remove only pandas duplicate suffixes like .1, .2
                y_label_clean = str(y_col)

                if y_label_clean.rsplit(".", 1)[-1].isdigit():
                    y_label_clean = y_label_clean.rsplit(".", 1)[0]

                last_y_label = y_label_clean

        if plotted_count == 0:
            messagebox.showerror(
                "No plottable data",
                "No numeric intensity columns were found."
            )
            return

        ax.set_xlabel(x_col)

        # Remove pandas duplicate suffixes like .1, .2
        ax.set_ylabel(last_y_label)
        #ax.set_title("Stacked spectra")
        ax.grid(False)

        #ax.legend(fontsize=8)
        ax.set_yscale(self.y_scale.get())
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _selected_index(self) -> Optional[int]:
        selection = self.file_listbox.curselection()
        if not selection:
            return None
        return int(selection[0])

    def _on_file_select(self, _event) -> None:
        idx = self._selected_index()
        if idx is None or idx >= len(self.file_order):
            self.y_combo["values"] = []
            self.y_combo.set("")
            return

        path = self.file_order[idx]
        df = self.dataframes[path]
        columns = list(df.columns)
        self.y_combo["values"] = columns

        current_y = self.column_selections[path].get()
        if current_y not in columns:
            current_y = columns[0]
            self.column_selections[path].set(current_y)

        self.y_combo.set(current_y)

    def _update_selected_y_column(self, _event) -> None:
        idx = self._selected_index()
        if idx is None:
            return

        path = self.file_order[idx]
        self.column_selections[path].set(self.y_combo.get())

    def _refresh_file_list(self) -> None:
        self.file_listbox.delete(0, tk.END)
        for path in self.file_order:
            self.file_listbox.insert(tk.END, Path(path).name)

    def _refresh_x_column_options(self) -> None:
        if not self.file_order:
            self.x_combo["values"] = []
            self.x_column.set("")
            return

        common_columns = set(self.dataframes[self.file_order[0]].columns)
        for path in self.file_order[1:]:
            common_columns &= set(self.dataframes[path].columns)

        sorted_columns = sorted(common_columns)
        self.x_combo["values"] = sorted_columns

        if sorted_columns:
            if self.x_column.get() not in sorted_columns:
                self.x_column.set(self._suggest_x_column(sorted_columns))
        else:
            self.x_column.set("")

    @staticmethod
    def _numeric_columns(df: pd.DataFrame) -> List[str]:
        return [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]

    @staticmethod
    def _suggest_x_column(columns: List[str]) -> str:
        priority_names = ["time", "timestamp", "date", "datetime", "x"]
        lower_map = {col.lower(): col for col in columns}
        for name in priority_names:
            if name in lower_map:
                return lower_map[name]
        return columns[0]


def main() -> None:
    root = tk.Tk()
    try:
        ttk.Style(root).theme_use("clam")
    except tk.TclError:
        pass

    CSVPlotStackerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()