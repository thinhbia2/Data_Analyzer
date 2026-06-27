import os
import numpy as np
import sif_parser
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from datetime import datetime

class SIFConverterGUI:
    def __init__(self, parent):
        self.parent = parent

        self.frame = ttk.Frame(parent, padding=20)
        self.frame.pack(fill="both", expand=True)

        self.status = tk.StringVar(value="Select a folder containing .sif files.")

        self.open_button = ttk.Button(
            self.frame,
            text="Open Folder",
            command=self.open_folder
        )
        self.open_button.pack(pady=20)

        self.status_label = ttk.Label(
            self.frame,
            textvariable=self.status,
            wraplength=700
        )
        self.status_label.pack(pady=10)

    def open_folder(self):
        folder_path = filedialog.askdirectory(
            title="Select folder containing .sif files"
        )

        if not folder_path:
            self.status.set("No folder selected.")
            return

        try:
            converted, failed, output_folder = self.convert_folder(folder_path)

            self.status.set(
                f"Done.\nConverted: {converted} file(s)\n"
                f"Failed: {failed} file(s)\n"
                f"Output folder:\n{output_folder}"
            )

            messagebox.showinfo(
                "Conversion complete",
                f"Converted {converted} file(s).\nFailed {failed} file(s)."
            )

        except Exception as exc:
            self.status.set(f"Error: {exc}")
            messagebox.showerror("Conversion error", str(exc))

    def convert_folder(self, folder_path):
        hc = 1239.841984
        timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
        energy_folder = os.path.join(folder_path, f"csv_energy_{timestamp}")
        os.makedirs(energy_folder, exist_ok=True)

        wavelength_folder = os.path.join(folder_path,f"csv_wavelength_{timestamp}")
        os.makedirs(wavelength_folder, exist_ok=True)

        converted = 0
        failed = 0

        for filename in os.listdir(folder_path):
            if filename.lower().endswith(".sif"):
                file_path = os.path.join(folder_path, filename)

                try:
                    data, info = sif_parser.np_open(file_path)
                    arr = np.asarray(data)

                    # Get intensity data
                    if arr.ndim == 3:
                        # Kinetic mode: (frames, 1, pixels)
                        if arr.shape[1] == 1:
                            intensity_data = arr[:, 0, :]   # -> (frames, pixels)

                        # Alternative layout: (frames, pixels, 1)
                        elif arr.shape[2] == 1:
                            intensity_data = arr[:, :, 0]

                        else:
                            # fallback
                            intensity_data = arr.reshape(arr.shape[0], -1)

                        # transpose -> rows=pixels, cols=spectra
                        intensity_data = intensity_data.T

                    elif arr.ndim == 2:
                        # Single spectrum already 2D
                        # Usually shape: (1, pixels) or (pixels, 1)

                        if arr.shape[0] == 1:
                            intensity_data = arr.T

                        elif arr.shape[1] == 1:
                            intensity_data = arr

                        else:
                            # Assume rows=spectra, cols=pixels
                            intensity_data = arr.T

                    else:
                        # 1D single spectrum
                        intensity_data = arr.reshape(-1, 1)

                    n_pixels = intensity_data.shape[0]
                    pixels = np.arange(n_pixels)
                    # Get calibration coefficients
                    calib = info.get('Calibration_data')
                    n_spectra = intensity_data.shape[1]

                    if calib is not None and len(calib) >= 2:
                        # Polynomial wavelength calculation
                        wavelength = np.zeros(n_pixels)

                        for i, c in enumerate(calib):
                            wavelength += c * pixels**i

                        valid = np.isfinite(wavelength) & (wavelength > 0)

                        wavelength = wavelength[valid]
                        intensity_data = intensity_data[valid, :]

                        energy = hc / wavelength
                        sort_idx = np.argsort(energy)

                        energy = energy[sort_idx]
                        wavelength = wavelength[sort_idx]
                        intensity_sorted = intensity_data[sort_idx, :]

                        wavelength_output = np.column_stack((wavelength, intensity_sorted))
                        energy_output = np.column_stack((energy, intensity_sorted))

                        if n_spectra == 1:
                            energy_header = "Energy (eV),Intensity (a.u.)"
                        else:
                            intensity_headers = [
                                f"Intensity (a.u.)"
                                for i in range(n_spectra)
                            ]
                            energy_header = "Energy (eV)," + ",".join(intensity_headers)
                    else:
                        energy_output = np.column_stack((pixels, intensity_data))

                        if n_spectra == 1:
                            energy_header = "Pixel,Intensity (a.u.)"
                        else:
                            intensity_headers = [
                                f"Intensity (a.u.)"
                                for i in range(n_spectra)
                            ]
                            energy_header = "Energy (eV)," + ",".join(intensity_headers)

                    output_filename = os.path.splitext(filename)[0] + ".csv"
                    output_path = os.path.join(energy_folder, output_filename)                    
                    np.savetxt(output_path, energy_output, delimiter=",", header=energy_header, comments='')

                    wavelength_header = energy_header.replace("Energy (eV)","Wavelength (nm)")
                    wavelength_output_filename = (os.path.splitext(filename)[0] + "_wavelength.csv")
                    wavelength_output_path = os.path.join(wavelength_folder,wavelength_output_filename)
                    np.savetxt(wavelength_output_path,wavelength_output,delimiter=",",header=wavelength_header,comments='')
                    converted += 1

                except Exception as e:
                    failed += 1

        return converted, failed, energy_folder

if __name__ == "__main__":
    root = tk.Tk()
    root.title("SIF Converter")
    app = SIFConverterGUI(root)
    root.mainloop()