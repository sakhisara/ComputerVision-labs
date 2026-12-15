
from pathlib import Path
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

class Application:

    def __init__(self, root):
        self.root = root
        self.root.title("VisionLab — Filters and Canny")
        self.root.geometry("1320x800")
        self.root.minsize(1100, 760)
        self.root.configure(bg="#eef2f7")
        self.image = None
        self.resultats = {}
        self.photos = {}
        self.delai = None
        self.filtre = tk.StringVar(value="Gaussian")
        self.noyau = tk.StringVar(value="5 × 5")
        self.seuil_bas = tk.StringVar(value="50")
        self.seuil_haut = tk.StringVar(value="150")
        self.statut = tk.StringVar(
            value="Choose an image to get started."
        )
        self.creer_interface()
        self.seuil_bas.trace_add("write", self.programmer_traitement)
        self.seuil_haut.trace_add("write", self.programmer_traitement)

    def creer_interface(self):
        
        # Color palette retained from the original project.
        self.bg, self.accent = "#eef2f7", "#a76490"
        self.ink, self.muted = "#39313e", "#756d7c"
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 9),
                        background="white", foreground=self.ink)
        style.configure("Accent.TButton", background=self.accent, foreground="white")
        style.map("Accent.TButton", background=[("active", "#AF7BB9")])
        style.configure("TRadiobutton", background="white", foreground=self.ink,
                        font=("Segoe UI", 10), padding=4)
        style.configure(
            "TCombobox",
            padding=6,
            fieldbackground="#F3E5EF",
            foreground="#39313e",
            selectbackground="#F3E5EF",
            selectforeground="#39313e",
            background="#a76490",
            arrowcolor="white"
        )

        style.map(
            "TCombobox",
            fieldbackground=[
                ("readonly", "#F3E5EF")
            ],
            foreground=[
                ("readonly", "#39313e")
            ],
            selectbackground=[
                ("focus", "#F3E5EF"),
                ("!focus", "#F3E5EF")
            ],
            selectforeground=[
                ("focus", "#39313e"),
                ("!focus", "#39313e")
            ]
        )
        style.configure("TSpinbox", padding=6)
        style.configure("TNotebook", background=self.bg, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(18, 10), font=("Segoe UI", 10))
        style.map("TNotebook.Tab", background=[("selected", "#a76490")],
                  foreground=[("selected", "white")])
        header = tk.Frame(self.root, bg=self.accent, padx=24, pady=16)
        header.pack(fill="x")
        brand = tk.Frame(header, bg=self.accent)
        brand.pack(side="left")
        tk.Label(brand, text="VISION LAB", bg=self.accent, fg="white",
                 font=("Segoe UI", 23, "bold")).pack(anchor="w")
        tk.Label(brand, text="Image Filtering & Edge Detection", bg=self.accent,
                 fg="white", font=("Segoe UI", 10)).pack(anchor="w")
        ttk.Button(header, text="＋  Choose an Image", command=self.choisir_image).pack(side="right")
        body = tk.Frame(self.root, bg=self.bg, padx=18, pady=18)
        body.pack(fill="both", expand=True)
        side = tk.Frame(body, bg="white", width=255, padx=18, pady=16)
        side.pack(side="left", fill="y", padx=(0, 18))
        side.pack_propagate(False)
        def label(text, size=10, color=None, bold=False):
            w = tk.Label(side, text=text, bg="white", fg=color or self.ink,
                         font=("Segoe UI", size, "bold" if bold else "normal"),
                         justify="left", anchor="w", wraplength=215)
            w.pack(fill="x", pady=(0, 6))
            return w
        def section(text):
            tk.Frame(side, bg=self.bg, height=1).pack(fill="x", pady=12)
            label(text, 10, "#B154B1", True)
        label("SETTINGS", 12, self.accent, True)
        label("Adjust the settings to see how the edges change.", 9, self.muted)
        section("01   SMOOTHING FILTER")
        for nom in ("Gaussian", "Median", "Bilateral","Mean"):
            ttk.Radiobutton(side, text=nom, variable=self.filtre, value=nom,
                            command=self.traiter).pack(anchor="w")
        section("02   KERNEL SIZE")
        choix = ttk.Combobox(side, textvariable=self.noyau,
                            values=[f"{n} × {n}" for n in range(1, 16, 2)],
                            state="readonly", width=16)
        choix.pack(fill="x")
        choix.bind("<<ComboboxSelected>>", self.traiter)
        
        section("03   CANNY THRESHOLDS")
        for titre, variable in (("Low Threshold", self.seuil_bas), ("High Threshold", self.seuil_haut)):
            row = tk.Frame(side, bg="white")
            row.pack(fill="x", pady=4)
            tk.Label(row, text=titre, bg="white", fg=self.ink,
                     font=("Segoe UI", 10)).pack(side="left")
            ttk.Spinbox(row, from_=0, to=255, textvariable=variable,
                        width=6).pack(side="right")
        
        ttk.Button(side, text="Reset Settings", command=self.reinitialiser).pack(fill="x", pady=(10, 6))
        self.export = ttk.Button(side, text="Export Edges", style="Accent.TButton",
                                 command=self.exporter, state="disabled")
        self.export.pack(fill="x")
        main = tk.Frame(body, bg=self.bg)
        main.pack(side="left", fill="both", expand=True)
        tk.Label(main, text="Image Processing", bg=self.bg, fg=self.ink,
                 font=("Segoe UI", 20, "bold")).pack(anchor="w")
        self.info = tk.StringVar(value="Load an image to start your analysis.")
        tk.Label(main, textvariable=self.info, bg=self.bg, fg=self.muted,
                 font=("Segoe UI", 10), anchor="w").pack(fill="x", pady=(4, 16))
        tabs = ttk.Notebook(main)
        tabs.pack(fill="both", expand=True)
        self.panneaux = {}
        for tabname, titles in (("Processing", ("Original Image", "Filtered Image", "Canny Edges")),
                                ("Comparison of Three Filters", ("Gaussian + Canny", "Median + Canny", "Bilateral + Canny"))):
            page = tk.Frame(tabs, bg=self.bg)
            tabs.add(page, text=tabname)
            page.rowconfigure(0, weight=1)
            for col, title in enumerate(titles):
                page.columnconfigure(col, weight=1, uniform="images")
                card = tk.Frame(page, bg="white", padx=8, pady=10)
                card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0), pady=12)
                tk.Label(card, text=title, bg="white", fg=self.accent,
                         font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(2, 10))
                canvas = tk.Canvas(card, bg="#D9D5DA", highlightthickness=0, width=1, height=1)
                canvas.pack(fill="both", expand=True)
                self.panneaux[title] = canvas
                canvas.bind("<Configure>", lambda e, nom=title: self.afficher(nom))
                tk.Label(card, text="Preview with Original Aspect Ratio", bg="white", fg=self.muted,
                         font=("Segoe UI", 9)).pack(anchor="w", pady=(8, 0))
        
        tk.Label(self.root, textvariable=self.statut, anchor="w", bg="white",
                 fg=self.ink, padx=20, pady=10, font=("Segoe UI", 9)).pack(fill="x")

    def reinitialiser(self):
        self.filtre.set("Gaussian")
        self.noyau.set("5 × 5")
        self.seuil_bas.set("50")
        self.seuil_haut.set("150")
        self.traiter()

    def exporter(self):
        if "Canny Edges" not in self.resultats:
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="Export Edges",
                    defaultextension=".png", filetypes=[("PNG Image", "*.png")])
        if path:
            try:
                ok, data = cv2.imencode(".png", self.resultats["Canny Edges"])
                if not ok:
                    raise ValueError("PNG encoding failed.")
                data.tofile(path)
                self.statut.set("Edges exported: " + Path(path).name)
            except (OSError, ValueError, cv2.error) as err:
                messagebox.showerror("Export Failed", str(err), parent=self.root)

    def choisir_image(self):
        chemin = filedialog.askopenfilename(
            parent=self.root,
            title="Choose an Image",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("All Files", "*.*")
            ]
        )
        if not chemin:
            return
        try:
            # Support file paths containing accented characters.
            donnees = np.fromfile(chemin, dtype=np.uint8)
            nouvelle_image = cv2.imdecode(
                donnees, cv2.IMREAD_COLOR
            )
            if nouvelle_image is None:
                raise ValueError("Unable to read this image.")
            self.image = nouvelle_image
            h, w = self.image.shape[:2]
            self.info.set(f"{Path(chemin).name[:65]}   •   {w} × {h} pixels")
            self.traiter()
        except (OSError, ValueError, cv2.error) as erreur:
            messagebox.showerror(
                "Error", str(erreur), parent=self.root
            )

    def programmer_traitement(self, *args):
        # Allow time to enter the full value.
        if self.delai is not None:
            self.root.after_cancel(self.delai)
        self.delai = self.root.after(
            250, self.traiter_apres_delai
        )

    def traiter_apres_delai(self):
        self.delai = None
        self.traiter()

    def traiter(self, event=None):
        if self.image is None:
            return
        self.export.configure(state="disabled")
        try:
            bas = int(self.seuil_bas.get())
            haut = int(self.seuil_haut.get())
        except ValueError:
            self.statut.set(
                "Enter two integers for the thresholds."
            )
            return
        if not (0 <= bas <= haut <= 255):
            self.statut.set(
                "Use 0 ≤ low threshold ≤ high threshold ≤ 255."
            )
            return
        taille = int(self.noyau.get().split(" × ")[0])
        filtre = self.filtre.get()
        # 1. Convert to grayscale
        gris = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        # 2. Filter the image to reduce noise
        if taille == 1:
            filtree = gris.copy()
        elif filtre == "Gaussian":
            filtree = cv2.GaussianBlur(
                gris, (taille, taille), 0
            )
        elif filtre == "Median":
            filtree = cv2.medianBlur(gris, taille)
        elif filtre == "Bilateral":
            filtree = cv2.bilateralFilter(
                gris,
                d=taille,
                sigmaColor=75,
                sigmaSpace=75
            )
        else:
            filtree = cv2.blur(gris, (taille, taille))
        # 3. Detect edges
        # Canny computes the image gradients internally.
        contours = cv2.Canny(filtree, bas, haut)
        self.resultats = {
            "Original Image": self.image,
            "Filtered Image": filtree,
            "Canny Edges": contours
        }
        # Apply all three methods to the same image using the same settings.
        operations = {
            "Gaussian": lambda: cv2.GaussianBlur(gris, (taille, taille), 0),
            "Median": lambda: cv2.medianBlur(gris, taille),
            "Bilateral": lambda: cv2.bilateralFilter(gris, taille, 75, 75)
        }
        for nom, operation in operations.items():
            base = gris if taille == 1 else operation()
            self.resultats[nom + " + Canny"] = cv2.Canny(base, bas, haut)
        for titre in self.panneaux:
            self.afficher(titre)
        self.export.configure(state="normal")
        self.statut.set(
            f"Filter: {filtre}   |   Kernel: {taille} × {taille}"
            f"   |   Canny thresholds: {bas} / {haut}"
        )

    def afficher(self, titre):
        canvas = self.panneaux[titre]
        canvas.delete("all")
        largeur = canvas.winfo_width()
        hauteur = canvas.winfo_height()
        if titre not in self.resultats:
            canvas.create_text(
                largeur // 2,
                hauteur // 2,
                text="Choose an image",
                fill="#141314",
                font=("Segoe UI", 11)
            )
            return
        image = self.resultats[titre]
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image)
        # Resize the preview while preserving the aspect ratio.
        image_pil.thumbnail(
            (max(1, largeur - 12), max(1, hauteur - 12)),
            Image.Resampling.LANCZOS
        )
        photo = ImageTk.PhotoImage(image_pil)
        self.photos[titre] = photo
        canvas.create_image(
            largeur // 2,
            hauteur // 2,
            image=photo,
            anchor="center"
        )

if __name__ == "__main__":
    root = tk.Tk()
    application = Application(root)
    root.mainloop()
