"""
Medical Image Segmentation Viewer
---------------------------------
Modern interactive application using CustomTkinter for visualizing 
CT scans, ground truth masks, and model predictions with TP/FP/FN overlay.
"""

import customtkinter as ctk
from tkinter import messagebox
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from pathlib import Path

# Import models (from local directory)
from hooknet import HookNet2D
from unet import UNet2D
from nnunet import nnUNet2D

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"

# Base data path
BASE_PATH = Path(__file__).parent.parent.parent

# ===== CustomTkinter Theme Configuration =====
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

# Custom colors
COLORS = {
    "bg": "#f4e7f8",
    "card": "#ffffff",
    "primary": "#9b59b6",
    "primary_hover": "#8e44ad",
    "success": "#27ae60",
    "success_hover": "#219a52",
    "text": "#2c3e50",
    "text_light": "#7f8c8d",
    "warning": "#f39c12",
    "error": "#e74c3c",
    "plot_bg": "#faf5fc",
}


class SegmentationViewer(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Window configuration
        self.title("🧠 Medical Image Segmentation Viewer")
        self.geometry("1550x950")
        self.configure(fg_color=COLORS["bg"])
        self.minsize(1300, 850)
        
        # Model variables
        self.model = None
        self.model_name = ctk.StringVar(value="unet")
        
        # Data variables
        self.split = ctk.StringVar(value="train")
        self.patient = ctk.StringVar()
        self.slice_id = ctk.StringVar()
        
        # Available checkpoints
        self.checkpoints = {
            "unet": BASE_PATH / "checkpoints" / "best_unet.pth",
            "hooknet": BASE_PATH / "checkpoints" / "best_hooknet.pth",
            "nnunet": None
        }
        
        # Store images for enlarged view
        self.current_images = {
            "CT": None,
            "GT Mask": None,
            "Prediction": None,
            "Overlay": None
        }
        self.image_titles = ["CT", "GT Mask", "Prediction", "Overlay"]
        
        self._setup_ui()
        self._load_patients()
    
    def _setup_ui(self):
        """Setup the modern UI."""
        # Configure grid
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # ===== Left Sidebar =====
        sidebar = ctk.CTkFrame(self, fg_color=COLORS["bg"], width=320)
        sidebar.grid(row=0, column=0, sticky="nsw", padx=20, pady=20)
        sidebar.grid_propagate(False)
        
        # Title
        title = ctk.CTkLabel(
            sidebar, 
            text="🧠 Segmentation Viewer",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=COLORS["primary"]
        )
        title.pack(pady=(0, 25), anchor="w")
        
        # --- Model Selection Card ---
        model_card = ctk.CTkFrame(sidebar, fg_color=COLORS["card"], corner_radius=15)
        model_card.pack(fill="x", pady=(0, 15))
        
        ctk.CTkLabel(
            model_card,
            text="Select Model",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLORS["text"]
        ).pack(anchor="w", padx=20, pady=(15, 10))
        
        # Radio buttons for models
        models = [("U-Net", "unet"), ("HookNet", "hooknet"), ("nnU-Net", "nnunet")]
        for text, value in models:
            rb = ctk.CTkRadioButton(
                model_card,
                text=text,
                variable=self.model_name,
                value=value,
                command=self._on_model_change,
                font=ctk.CTkFont(size=13),
                fg_color=COLORS["primary"],
                hover_color=COLORS["primary_hover"],
                border_color=COLORS["primary"]
            )
            rb.pack(anchor="w", padx=25, pady=4)
        
        # Load model button
        self.load_btn = ctk.CTkButton(
            model_card,
            text="Load Model",
            command=self._load_model,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            corner_radius=10,
            height=40
        )
        self.load_btn.pack(fill="x", padx=20, pady=(15, 10))
        
        # Model status
        self.model_status = ctk.CTkLabel(
            model_card,
            text="⚪ No model loaded",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["warning"]
        )
        self.model_status.pack(anchor="w", padx=20, pady=(0, 15))
        
        # --- Data Selection Card ---
        data_card = ctk.CTkFrame(sidebar, fg_color=COLORS["card"], corner_radius=15)
        data_card.pack(fill="x", pady=(0, 15))
        
        ctk.CTkLabel(
            data_card,
            text="Select Data",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLORS["text"]
        ).pack(anchor="w", padx=20, pady=(15, 10))
        
        # Dataset split
        ctk.CTkLabel(
            data_card,
            text="Dataset Split:",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["text_light"]
        ).pack(anchor="w", padx=20, pady=(5, 2))
        
        self.split_menu = ctk.CTkOptionMenu(
            data_card,
            variable=self.split,
            values=["train", "val", "test"],
            command=lambda _: self._load_patients(),
            font=ctk.CTkFont(size=12),
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"],
            button_hover_color=COLORS["primary_hover"],
            dropdown_fg_color=COLORS["card"],
            dropdown_hover_color=COLORS["bg"],
            corner_radius=8,
            width=240
        )
        self.split_menu.pack(padx=20, pady=(0, 10), anchor="w")
        
        # Patient ID
        ctk.CTkLabel(
            data_card,
            text="Patient ID:",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["text_light"]
        ).pack(anchor="w", padx=20, pady=(5, 2))
        
        self.patient_menu = ctk.CTkOptionMenu(
            data_card,
            variable=self.patient,
            values=[""],
            command=lambda _: self._load_slices(),
            font=ctk.CTkFont(size=12),
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"],
            button_hover_color=COLORS["primary_hover"],
            dropdown_fg_color=COLORS["card"],
            dropdown_hover_color=COLORS["bg"],
            corner_radius=8,
            width=240
        )
        self.patient_menu.pack(padx=20, pady=(0, 10), anchor="w")
        
        # Slice
        ctk.CTkLabel(
            data_card,
            text="Slice:",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["text_light"]
        ).pack(anchor="w", padx=20, pady=(5, 2))
        
        self.slice_menu = ctk.CTkOptionMenu(
            data_card,
            variable=self.slice_id,
            values=[""],
            command=lambda _: self._update_slice_info(),
            font=ctk.CTkFont(size=12),
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"],
            button_hover_color=COLORS["primary_hover"],
            dropdown_fg_color=COLORS["card"],
            dropdown_hover_color=COLORS["bg"],
            corner_radius=8,
            width=240
        )
        self.slice_menu.pack(padx=20, pady=(0, 15), anchor="w")
        
        # --- Visualize Button ---
        self.viz_btn = ctk.CTkButton(
            sidebar,
            text="✨ Visualize",
            command=self._visualize,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
            corner_radius=12,
            height=50,
            state="disabled"
        )
        self.viz_btn.pack(fill="x", pady=(5, 10))
        
        # --- Compare All Models Button ---
        self.compare_btn = ctk.CTkButton(
            sidebar,
            text="🔄 Compare All Models",
            command=self._compare_all_models,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#3498db",
            hover_color="#2980b9",
            corner_radius=12,
            height=40,
            state="disabled"
        )
        self.compare_btn.pack(fill="x", pady=(0, 10))
        
        # --- Legend Card ---
        legend_card = ctk.CTkFrame(sidebar, fg_color=COLORS["card"], corner_radius=15)
        legend_card.pack(fill="x", pady=(0, 15))
        
        ctk.CTkLabel(
            legend_card,
            text="Color Legend",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLORS["text"]
        ).pack(anchor="w", padx=20, pady=(15, 10))
        
        legends = [
            ("True Positive (TP)", "#66D980"),   # Medium green
            ("False Positive (FP)", "#F26666"),  # Medium red
            ("False Negative (FN)", "#FFE64D"),  # Medium yellow
            ("True Negative (TN)", "#B399D9"),   # Medium purple
        ]
        
        for text, color in legends:
            leg_frame = ctk.CTkFrame(legend_card, fg_color="transparent")
            leg_frame.pack(fill="x", padx=20, pady=3)
            
            # Color dot
            dot = ctk.CTkLabel(
                leg_frame,
                text="●",
                font=ctk.CTkFont(size=18),
                text_color=color,
                width=25
            )
            dot.pack(side="left")
            
            ctk.CTkLabel(
                leg_frame,
                text=text,
                font=ctk.CTkFont(size=12),
                text_color=COLORS["text"]
            ).pack(side="left", padx=(5, 0))
        
        # Padding at bottom
        ctk.CTkLabel(legend_card, text="").pack(pady=5)
        
        # --- Device Info ---
        device_label = ctk.CTkLabel(
            sidebar,
            text=f"💻 Device: {device.upper()}",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["text_light"]
        )
        device_label.pack(anchor="w", pady=(10, 0))
        
        # ===== Right Panel - Visualization =====
        viz_frame = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=20)
        viz_frame.grid(row=0, column=1, sticky="nsew", padx=(0, 20), pady=20)
        
        # Matplotlib figure
        self.fig, self.axes = plt.subplots(1, 4, figsize=(14, 4.5), facecolor=COLORS["card"])
        self.fig.subplots_adjust(wspace=0.08, left=0.02, right=0.98, top=0.88, bottom=0.05)
        
        for ax in self.axes:
            ax.set_facecolor(COLORS["plot_bg"])
            ax.axis("off")
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=viz_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=15, pady=15)
        self.canvas.draw()
        
        # Add click event to enlarge images
        self.canvas.mpl_connect('button_press_event', self._on_plot_click)
        
        # --- Slice Navigation (below pictures) ---
        nav_frame = ctk.CTkFrame(viz_frame, fg_color="transparent")
        nav_frame.pack(fill="x", pady=(0, 10))
        
        # Previous button
        self.prev_btn = ctk.CTkButton(
            nav_frame,
            text="◀ Previous",
            command=self._prev_slice,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            corner_radius=10,
            height=38,
            width=130,
            state="disabled"
        )
        self.prev_btn.pack(side="left", padx=(20, 10))
        
        # Slice info label (centered)
        self.slice_info_label = ctk.CTkLabel(
            nav_frame,
            text="Slice: - / -",
            font=ctk.CTkFont(size=13),
            text_color=COLORS["text"]
        )
        self.slice_info_label.pack(side="left", expand=True)
        
        # Next button
        self.next_btn = ctk.CTkButton(
            nav_frame,
            text="Next ▶",
            command=self._next_slice,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            corner_radius=10,
            height=38,
            width=130,
            state="disabled"
        )
        self.next_btn.pack(side="right", padx=(10, 20))
        
        # Hint label
        hint_label = ctk.CTkLabel(
            viz_frame,
            text="💡 Click on any image to enlarge",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["text_light"]
        )
        hint_label.pack(pady=(0, 10))
    
    def _on_plot_click(self, event):
        """Handle click on plot to show enlarged view."""
        if event.inaxes is None:
            return
        
        # Find which axes was clicked
        for i, ax in enumerate(self.axes):
            if event.inaxes == ax:
                title = self.image_titles[i]
                img_data = self.current_images.get(title)
                if img_data is not None:
                    self._show_enlarged_image(title, img_data)
                break
    
    def _show_enlarged_image(self, title, img_data):
        """Show enlarged image in a popup window."""
        # Create popup window
        popup = ctk.CTkToplevel(self)
        popup.title(f"🔍 {title}")
        popup.geometry("700x700")
        popup.configure(fg_color=COLORS["bg"])
        popup.transient(self)
        popup.grab_set()
        
        # Center the popup
        popup.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() - 700) // 2
        y = self.winfo_y() + (self.winfo_height() - 700) // 2
        popup.geometry(f"+{x}+{y}")
        
        # Title label
        title_label = ctk.CTkLabel(
            popup,
            text=title,
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=COLORS["primary"]
        )
        title_label.pack(pady=(15, 10))
        
        # Frame for the image
        img_frame = ctk.CTkFrame(popup, fg_color=COLORS["card"], corner_radius=15)
        img_frame.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        
        # Create matplotlib figure for enlarged image
        fig_popup, ax_popup = plt.subplots(figsize=(6, 6), facecolor=COLORS["card"])
        ax_popup.set_facecolor(COLORS["plot_bg"])
        ax_popup.axis("off")
        
        # Display image
        if title in ["CT", "GT Mask", "Prediction"]:
            ax_popup.imshow(img_data, cmap="gray")
        else:  # Overlay
            ax_popup.imshow(img_data)
        
        fig_popup.tight_layout()
        
        canvas_popup = FigureCanvasTkAgg(fig_popup, master=img_frame)
        canvas_popup.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        canvas_popup.draw()
        
        # Close button
        close_btn = ctk.CTkButton(
            popup,
            text="Close",
            command=lambda: (plt.close(fig_popup), popup.destroy()),
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            corner_radius=10,
            height=40,
            width=120
        )
        close_btn.pack(pady=(0, 15))
        
        # Handle window close
        popup.protocol("WM_DELETE_WINDOW", lambda: (plt.close(fig_popup), popup.destroy()))

    def _on_model_change(self):
        """Handle model selection change."""
        self.model = None
        self.model_status.configure(text="⚪ No model loaded", text_color=COLORS["warning"])
        self._update_viz_button()
    
    def _load_model(self):
        """Load the selected model."""
        model_name = self.model_name.get()
        checkpoint_path = self.checkpoints.get(model_name)
        
        if checkpoint_path is None:
            messagebox.showwarning("Not Available", 
                                   f"{model_name.upper()} checkpoint is not available yet.")
            return
        
        if not checkpoint_path.exists():
            messagebox.showerror("Error", f"Checkpoint not found:\n{checkpoint_path}")
            return
        
        try:
            self.model_status.configure(text="⏳ Loading...", text_color=COLORS["warning"])
            self.update()
            
            if model_name == "unet":
                self.model = UNet2D(n_channels=1, n_classes=1).to(device)
            elif model_name == "hooknet":
                self.model = HookNet2D(n_channels=1, n_classes=1).to(device)
            elif model_name == "nnunet":
                self.model = nnUNet2D(n_channels=1, n_classes=1, deep_supervision=False).to(device)
            else:
                return
            
            state_dict = torch.load(str(checkpoint_path), map_location=device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            
            self.model_status.configure(
                text=f"✅ {model_name.upper()} loaded",
                text_color=COLORS["success"]
            )
            self._update_viz_button()
            
        except Exception as e:
            self.model = None
            self.model_status.configure(text="❌ Load failed", text_color=COLORS["error"])
            messagebox.showerror("Error", f"Failed to load model:\n{e}")
    
    def _load_patients(self):
        """Load patient IDs for the selected split."""
        split = self.split.get()
        images_dir = BASE_PATH / "data" / split / "images"
        
        if not images_dir.exists():
            self.patient_menu.configure(values=[""])
            self.patient.set("")
            self._update_slice_info()
            return
        
        patients = sorted([p.name for p in images_dir.iterdir() if p.is_dir()])
        
        if patients:
            self.patient_menu.configure(values=patients)
            self.patient.set(patients[0])
            self._load_slices()
        else:
            self.patient_menu.configure(values=[""])
            self.patient.set("")
            self.slice_menu.configure(values=[""])
            self.slice_id.set("")
            self._update_slice_info()
        
        self._update_viz_button()
    
    def _load_slices(self):
        """Load slice IDs for the selected patient."""
        split = self.split.get()
        patient = self.patient.get()
        
        if not patient:
            return
        
        images_dir = BASE_PATH / "data" / split / "images" / patient
        
        if not images_dir.exists():
            self.slice_menu.configure(values=[""])
            self.slice_id.set("")
            return
        
        slices = sorted([p.stem for p in images_dir.glob("*.png")])
        
        if slices:
            self.slice_menu.configure(values=slices)
            self.slice_id.set(slices[0])
        else:
            self.slice_menu.configure(values=[""])
            self.slice_id.set("")
        
        self._update_viz_button()
        self._update_slice_info()
    
    def _get_current_slice_index(self):
        """Get current slice index and total slices."""
        slices = list(self.slice_menu._values)
        current = self.slice_id.get()
        if current and current in slices:
            return slices.index(current), len(slices)
        return -1, len(slices)
    
    def _update_slice_info(self):
        """Update slice info label and navigation buttons."""
        idx, total = self._get_current_slice_index()
        if idx >= 0 and total > 0:
            self.slice_info_label.configure(text=f"Slice: {idx + 1} / {total}")
            
            # Update navigation buttons
            if idx > 0:
                self.prev_btn.configure(state="normal")
            else:
                self.prev_btn.configure(state="disabled")
            
            if idx < total - 1:
                self.next_btn.configure(state="normal")
            else:
                self.next_btn.configure(state="disabled")
        else:
            self.slice_info_label.configure(text="Slice: - / -")
            self.prev_btn.configure(state="disabled")
            self.next_btn.configure(state="disabled")
    
    def _prev_slice(self):
        """Go to previous slice."""
        slices = list(self.slice_menu._values)
        idx, total = self._get_current_slice_index()
        if idx > 0:
            self.slice_id.set(slices[idx - 1])
            self._update_slice_info()
            if self.model is not None:
                self._visualize()
    
    def _next_slice(self):
        """Go to next slice."""
        slices = list(self.slice_menu._values)
        idx, total = self._get_current_slice_index()
        if idx < total - 1:
            self.slice_id.set(slices[idx + 1])
            self._update_slice_info()
            if self.model is not None:
                self._visualize()
    
    def _update_viz_button(self):
        """Update visualize and compare button states."""
        if self.model is not None and self.patient.get() and self.slice_id.get():
            self.viz_btn.configure(state="normal")
        else:
            self.viz_btn.configure(state="disabled")
        
        # Compare button only needs patient and slice selected
        if self.patient.get() and self.slice_id.get():
            self.compare_btn.configure(state="normal")
        else:
            self.compare_btn.configure(state="disabled")
    
    def _load_image(self, path):
        """Load grayscale image."""
        return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype("float32")
    
    def _normalize(self, img):
        """Normalize image."""
        return (img - img.mean()) / (img.std() + 1e-5)
    
    def _predict_slice(self, img):
        """Run model prediction on image."""
        img_norm = self._normalize(img)
        img_tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)
        
        with torch.no_grad():
            logits = self.model(img_tensor)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred = (prob > 0.5).astype("float32")
        
        return pred
    
    def _predict_with_model(self, model, img):
        """Run prediction with a specific model."""
        img_norm = self._normalize(img)
        img_tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)
        
        with torch.no_grad():
            logits = model(img_tensor)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred = (prob > 0.5).astype("float32")
        
        return pred
    
    def _create_overlay(self, img, gt, pred):
        """Create overlay visualization."""
        gt_bool = gt.astype(bool)
        pred_bool = pred.astype(bool)
        
        TP = gt_bool & pred_bool
        FP = (~gt_bool) & pred_bool
        FN = gt_bool & (~pred_bool)
        
        ct_norm = (img - img.min()) / (img.max() - img.min() + 1e-8)
        ct_rgb = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)
        purple_tint = np.array([0.75, 0.65, 0.90])
        overlay = ct_rgb * purple_tint
        
        color_tp = np.array([0.40, 0.85, 0.50])  # Medium green
        color_fp = np.array([0.95, 0.40, 0.40])  # Medium red
        color_fn = np.array([1.0, 0.90, 0.30])   # Medium yellow
        
        alpha = 0.72
        
        for mask, color in [(TP, color_tp), (FP, color_fp), (FN, color_fn)]:
            overlay[mask] = (1 - alpha) * overlay[mask] + alpha * color
        
        return overlay
    
    def _compare_all_models(self):
        """Compare predictions from all available models."""
        split = self.split.get()
        patient = self.patient.get()
        slice_id = self.slice_id.get()
        
        img_path = BASE_PATH / "data" / split / "images" / patient / f"{slice_id}.png"
        msk_path = BASE_PATH / "data" / split / "masks" / patient / f"{slice_id}.png"
        
        if not img_path.exists():
            messagebox.showerror("Error", f"Image not found:\n{img_path}")
            return
        
        if not msk_path.exists():
            messagebox.showerror("Error", f"Mask not found:\n{msk_path}")
            return
        
        # Load image and mask
        img = self._load_image(img_path)
        msk = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
        gt = (msk > 0).astype("float32")
        
        # Models to compare
        model_configs = [
            ("U-Net", "unet", UNet2D, {}),
            ("HookNet", "hooknet", HookNet2D, {}),
            ("nnU-Net", "nnunet", nnUNet2D, {"deep_supervision": False}),
        ]
        
        # Load models and get predictions
        results = []
        available_models = []
        
        for name, key, model_class, kwargs in model_configs:
            checkpoint_path = self.checkpoints.get(key)
            if checkpoint_path is None or not checkpoint_path.exists():
                continue
            
            try:
                model = model_class(n_channels=1, n_classes=1, **kwargs).to(device)
                state_dict = torch.load(str(checkpoint_path), map_location=device)
                model.load_state_dict(state_dict)
                model.eval()
                
                pred = self._predict_with_model(model, img)
                overlay = self._create_overlay(img, gt, pred)
                
                results.append((name, overlay))
                available_models.append(name)
                
                # Clear model from memory
                del model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
            except Exception as e:
                print(f"Failed to load {name}: {e}")
                continue
        
        if not results:
            messagebox.showwarning("No Models", "No model checkpoints available for comparison.")
            return
        
        # Create comparison popup
        self._show_comparison_popup(results, patient, slice_id, img, gt)
    
    def _show_comparison_popup(self, results, patient, slice_id, img, gt):
        """Show comparison of all models in a popup."""
        popup = ctk.CTkToplevel(self)
        popup.title(f"🔄 Model Comparison — {patient}/{slice_id}")
        popup.geometry("1200x700")
        popup.configure(fg_color=COLORS["bg"])
        popup.transient(self)
        popup.grab_set()
        
        # Center the popup
        popup.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() - 1200) // 2
        y = self.winfo_y() + (self.winfo_height() - 700) // 2
        popup.geometry(f"+{x}+{y}")
        
        # Title
        title_label = ctk.CTkLabel(
            popup,
            text=f"Model Comparison — {patient}/{slice_id}",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=COLORS["primary"]
        )
        title_label.pack(pady=(15, 10))
        
        # Frame for plots
        plot_frame = ctk.CTkFrame(popup, fg_color=COLORS["card"], corner_radius=15)
        plot_frame.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        
        # Create figure with subplots: CT, GT, then each model's overlay
        n_plots = 2 + len(results)  # CT + GT + overlays
        fig, axes = plt.subplots(1, n_plots, figsize=(3.5 * n_plots, 4), facecolor=COLORS["card"])
        fig.subplots_adjust(wspace=0.08, left=0.02, right=0.98, top=0.85, bottom=0.05)
        
        # Plot CT
        axes[0].set_facecolor(COLORS["plot_bg"])
        axes[0].axis("off")
        axes[0].set_title("CT", color=COLORS["text"], fontsize=12, fontweight="bold", pad=8)
        axes[0].imshow(img, cmap="gray")
        
        # Plot GT
        axes[1].set_facecolor(COLORS["plot_bg"])
        axes[1].axis("off")
        axes[1].set_title("GT Mask", color=COLORS["text"], fontsize=12, fontweight="bold", pad=8)
        axes[1].imshow(gt, cmap="gray")
        
        # Plot each model's overlay
        for i, (name, overlay) in enumerate(results):
            ax = axes[2 + i]
            ax.set_facecolor(COLORS["plot_bg"])
            ax.axis("off")
            ax.set_title(name, color=COLORS["text"], fontsize=12, fontweight="bold", pad=8)
            ax.imshow(overlay)
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        canvas.draw()
        
        # Legend frame
        legend_frame = ctk.CTkFrame(popup, fg_color=COLORS["card"], corner_radius=10)
        legend_frame.pack(fill="x", padx=20, pady=(0, 10))
        
        legend_items = [
            ("TP", "#66D980"), ("FP", "#F26666"), 
            ("FN", "#FFE64D"), ("TN", "#B399D9")
        ]
        
        legend_inner = ctk.CTkFrame(legend_frame, fg_color="transparent")
        legend_inner.pack(pady=8)
        
        for label, color in legend_items:
            item = ctk.CTkFrame(legend_inner, fg_color="transparent")
            item.pack(side="left", padx=15)
            ctk.CTkLabel(item, text="●", font=ctk.CTkFont(size=16), 
                        text_color=color).pack(side="left")
            ctk.CTkLabel(item, text=label, font=ctk.CTkFont(size=11),
                        text_color=COLORS["text"]).pack(side="left", padx=(3, 0))
        
        # Close button
        close_btn = ctk.CTkButton(
            popup,
            text="Close",
            command=lambda: (plt.close(fig), popup.destroy()),
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            corner_radius=10,
            height=40,
            width=120
        )
        close_btn.pack(pady=(0, 15))
        
        popup.protocol("WM_DELETE_WINDOW", lambda: (plt.close(fig), popup.destroy()))

    def _visualize(self):
        """Create and display the visualization."""
        split = self.split.get()
        patient = self.patient.get()
        slice_id = self.slice_id.get()
        
        img_path = BASE_PATH / "data" / split / "images" / patient / f"{slice_id}.png"
        msk_path = BASE_PATH / "data" / split / "masks" / patient / f"{slice_id}.png"
        
        if not img_path.exists():
            messagebox.showerror("Error", f"Image not found:\n{img_path}")
            return
        
        if not msk_path.exists():
            messagebox.showerror("Error", f"Mask not found:\n{msk_path}")
            return
        
        try:
            # Load image and mask
            img = self._load_image(img_path)
            msk = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
            
            # Binarize ground truth mask
            gt = (msk > 0).astype("float32")
            
            # Get prediction
            pred = self._predict_slice(img)
            
            # Clear previous plots
            for ax in self.axes:
                ax.clear()
                ax.set_facecolor(COLORS["plot_bg"])
                ax.axis("off")
            
            # Plot 1: CT Image
            self.axes[0].set_title("CT", color=COLORS["text"], fontsize=13, fontweight="bold", pad=10)
            self.axes[0].imshow(img, cmap="gray")
            
            # Plot 2: Ground Truth Mask
            self.axes[1].set_title("GT Mask", color=COLORS["text"], fontsize=13, fontweight="bold", pad=10)
            self.axes[1].imshow(gt, cmap="gray")
            
            # Plot 3: Prediction
            self.axes[2].set_title("Prediction", color=COLORS["text"], fontsize=13, fontweight="bold", pad=10)
            self.axes[2].imshow(pred, cmap="gray")
            
            # Plot 4: Overlay
            self.axes[3].set_title("Overlay", color=COLORS["text"], fontsize=13, fontweight="bold", pad=10)
            
            # Create overlay
            gt_bool = gt.astype(bool)
            pred_bool = pred.astype(bool)
            
            TP = gt_bool & pred_bool
            FP = (~gt_bool) & pred_bool
            FN = gt_bool & (~pred_bool)
            
            ct_norm = (img - img.min()) / (img.max() - img.min() + 1e-8)
            ct_rgb = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)
            purple_tint = np.array([0.75, 0.65, 0.90])
            overlay = ct_rgb * purple_tint
            
            color_tp = np.array([0.40, 0.85, 0.50])  # Medium green
            color_fp = np.array([0.95, 0.40, 0.40])  # Medium red
            color_fn = np.array([1.0, 0.90, 0.30])   # Medium yellow
            
            alpha = 0.72
            
            for mask, color in [(TP, color_tp), (FP, color_fp), (FN, color_fn)]:
                overlay[mask] = (1 - alpha) * overlay[mask] + alpha * color
            
            self.axes[3].imshow(overlay)
            
            # Store images for enlarged view
            self.current_images["CT"] = img
            self.current_images["GT Mask"] = gt
            self.current_images["Prediction"] = pred
            self.current_images["Overlay"] = overlay
            
            # Update canvas
            self.fig.tight_layout()
            self.canvas.draw()
            
            # Update window title
            self.title(f"🧠 Segmentation Viewer — {patient}/{slice_id}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Visualization failed:\n{e}")


def main():
    app = SegmentationViewer()
    app.mainloop()


if __name__ == "__main__":
    main()

