from datetime import datetime
from pathlib import Path
import json
import tkinter as tk
from tkinter import filedialog, messagebox

import torch
from PIL import Image, ImageTk

from src.config import BEST_MODEL_PATH, LOG_DIR
from src.predict import load_model, predict_image

class PneumoniaApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Pneumonia Detection")
        self.root.geometry("1180x760")
        self.root.configure(bg="#f4f6f8")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.selected_image_path = None
        self.preview_image = None
        self.last_result = None
        self.export_dir = Path("outputs") / "predictions"
        self.export_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_summary_path = LOG_DIR / "metrics_summary.json"
        self.metrics_summary = self._load_metrics_summary()

        self._build_ui()
        self._load_model()

    def _load_metrics_summary(self):
        if not self.metrics_summary_path.exists():
            return None
        try:
            with open(self.metrics_summary_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _build_ui(self):
        title = tk.Label(
            self.root,
            text="Chest X-ray Pneumonia Detection System",
            font=("Arial", 20, "bold"),
            bg="#f4f6f8",
            fg="#1f2933",
        )
        title.pack(pady=16)

        subtitle = tk.Label(
            self.root,
            text="Single-image inference and model evaluation overview",
            font=("Arial", 11),
            bg="#f4f6f8",
            fg="#52606d",
        )
        subtitle.pack(pady=4)

        button_frame = tk.Frame(self.root, bg="#f4f6f8")
        button_frame.pack(pady=12)

        tk.Button(
            button_frame,
            text="Select Image",
            width=18,
            height=2,
            command=self.select_image,
            bg="#2f855a",
            fg="white",
            font=("Arial", 11, "bold"),
            relief="flat",
        ).grid(row=0, column=0, padx=10)

        tk.Button(
            button_frame,
            text="Predict",
            width=18,
            height=2,
            command=self.run_prediction,
            bg="#1d4ed8",
            fg="white",
            font=("Arial", 11, "bold"),
            relief="flat",
        ).grid(row=0, column=1, padx=10)

        tk.Button(
            button_frame,
            text="Export Result",
            width=18,
            height=2,
            command=self.export_result,
            bg="#92400e",
            fg="white",
            font=("Arial", 11, "bold"),
            relief="flat",
        ).grid(row=0, column=2, padx=10)

        self.path_label = tk.Label(
            self.root,
            text="No image selected",
            font=("Arial", 10),
            bg="#f4f6f8",
            fg="#52606d",
            wraplength=1050,
        )
        self.path_label.pack(pady=6)

        main_frame = tk.Frame(self.root, bg="#f4f6f8")
        main_frame.pack(fill="both", expand=True, padx=18, pady=10)

        left_panel = tk.Frame(main_frame, bg="#f4f6f8")
        left_panel.pack(side="left", fill="both", expand=True)

        right_panel = tk.Frame(main_frame, bg="#f4f6f8", width=360)
        right_panel.pack(side="right", fill="y")
        right_panel.pack_propagate(False)

        image_frame = tk.Frame(
            left_panel,
            bg="white",
            bd=1,
            relief="solid",
            height=420,
        )
        image_frame.pack(fill="x", padx=10, pady=10)
        image_frame.pack_propagate(False)

        self.image_label = tk.Label(
            image_frame,
            text="Image Preview",
            bg="white",
            fg="#7b8794",
            font=("Arial", 12),
        )
        self.image_label.pack(expand=True)

        result_frame = tk.Frame(
            left_panel,
            bg="white",
            bd=1,
            relief="solid",
            height=250,
        )
        result_frame.pack(fill="both", expand=True, padx=10, pady=10)
        result_frame.pack_propagate(False)

        tk.Label(
            result_frame,
            text="Single Image Prediction",
            font=("Arial", 16, "bold"),
            bg="white",
            fg="#1f2933",
        ).pack(pady=12)

        self.result_text = tk.StringVar(value="Prediction: -")
        self.result_label = tk.Label(
            result_frame,
            textvariable=self.result_text,
            font=("Arial", 16, "bold"),
            bg="white",
            fg="#111827",
        )
        self.result_label.pack(pady=6)

        self.confidence_text = tk.StringVar(value="Confidence: -")
        tk.Label(
            result_frame,
            textvariable=self.confidence_text,
            font=("Arial", 12),
            bg="white",
            fg="#374151",
        ).pack(pady=4)

        self.detail_box = tk.Text(
            result_frame,
            height=7,
            width=65,
            font=("Consolas", 11),
            bg="#f8fafc",
            fg="#111827",
            bd=1,
            relief="solid",
        )
        self.detail_box.pack(padx=16, pady=12, fill="both", expand=True)
        self.detail_box.insert(
            "1.0",
            "Prediction details will appear here after you click Predict.",
        )
        self.detail_box.config(state="disabled")

        metrics_frame = tk.Frame(
            right_panel,
            bg="white",
            bd=1,
            relief="solid",
        )
        metrics_frame.pack(fill="both", expand=True, padx=10, pady=10)

        tk.Label(
            metrics_frame,
            text="Model Overview",
            font=("Arial", 16, "bold"),
            bg="white",
            fg="#1f2933",
        ).pack(pady=18)

        self.model_path_text = tk.StringVar(value=f"Model: {BEST_MODEL_PATH}")
        tk.Label(
            metrics_frame,
            textvariable=self.model_path_text,
            font=("Arial", 10),
            bg="white",
            fg="#4b5563",
            wraplength=300,
            justify="center",
        ).pack(pady=8)

        tk.Label(
            metrics_frame,
            text="Test Metrics",
            font=("Arial", 13, "bold"),
            bg="white",
            fg="#111827",
        ).pack(pady=14)

        self.accuracy_text = tk.StringVar(value="Accuracy: -")
        self.precision_text = tk.StringVar(value="Precision: -")
        self.recall_text = tk.StringVar(value="Recall: -")
        self.f1_text = tk.StringVar(value="F1-score: -")
        self.auc_text = tk.StringVar(value="ROC AUC: -")

        for text_var in [
            self.accuracy_text,
            self.precision_text,
            self.recall_text,
            self.f1_text,
            self.auc_text,
        ]:
            tk.Label(
                metrics_frame,
                textvariable=text_var,
                font=("Arial", 12),
                bg="white",
                fg="#374151",
            ).pack(pady=6)

        tk.Label(
            metrics_frame,
            text="Confusion Matrix",
            font=("Arial", 13, "bold"),
            bg="white",
            fg="#111827",
        ).pack(pady=16)

        self.cm_text = tk.StringVar(value="[[ -, - ], [ -, - ]]")
        tk.Label(
            metrics_frame,
            textvariable=self.cm_text,
            font=("Courier New", 12),
            bg="white",
            fg="#374151",
        ).pack(pady=6)

        self.metrics_hint_text = tk.StringVar()
        tk.Label(
            metrics_frame,
            textvariable=self.metrics_hint_text,
            font=("Arial", 10),
            bg="white",
            fg="#6b7280",
            wraplength=300,
            justify="center",
        ).pack(pady=18)

        self.export_hint_text = tk.StringVar(
            value="Export will save the latest single-image prediction."
        )
        tk.Label(
            metrics_frame,
            textvariable=self.export_hint_text,
            font=("Arial", 10),
            bg="white",
            fg="#6b7280",
            wraplength=300,
            justify="center",
        ).pack(pady=12)

        self.status_text = tk.StringVar(value=f"Model device: {self.device}")
        tk.Label(
            self.root,
            textvariable=self.status_text,
            font=("Arial", 10),
            bg="#f4f6f8",
            fg="#52606d",
        ).pack(pady=8)

        self._populate_metrics_panel()

    def _populate_metrics_panel(self):
        if not self.metrics_summary:
            self.metrics_hint_text.set(
                "Metrics summary not found. Run: python -m src.evaluate"
            )
            return

        self.accuracy_text.set(f"Accuracy: {self.metrics_summary['accuracy']:.4f}")
        self.precision_text.set(f"Precision: {self.metrics_summary['precision']:.4f}")
        self.recall_text.set(f"Recall: {self.metrics_summary['recall']:.4f}")
        self.f1_text.set(f"F1-score: {self.metrics_summary['f1']:.4f}")
        self.auc_text.set(f"ROC AUC: {self.metrics_summary['roc_auc']:.4f}")

        cm = self.metrics_summary.get("confusion_matrix", [[0, 0], [0, 0]])
        self.cm_text.set(f"[[{cm[0][0]}, {cm[0][1]}], [{cm[1][0]}, {cm[1][1]}]]")

        model_path = self.metrics_summary.get("best_model_path", str(BEST_MODEL_PATH))
        self.model_path_text.set(f"Model: {model_path}")

        self.metrics_hint_text.set(
            "These metrics are loaded from the latest evaluation summary."
        )

    def _load_model(self):
        try:
            self.model = load_model(self.device)
            self.status_text.set(f"Model loaded successfully on {self.device}")
        except Exception as exc:
            self.status_text.set("Model load failed")
            messagebox.showerror("Error", f"Failed to load model:\n{exc}")

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Chest X-ray Image",
            filetypes=[
                ("Image Files", "*.png;*.jpg;*.jpeg;*.bmp"),
                ("All Files", "*.*"),
            ],
        )

        if not file_path:
            return

        self.selected_image_path = Path(file_path)
        self.path_label.config(text=str(self.selected_image_path))
        self._show_image_preview(self.selected_image_path)

        self.last_result = None
        self.result_text.set("Prediction: -")
        self.result_label.config(fg="#111827")
        self.confidence_text.set("Confidence: -")
        self._set_detail_text("Prediction details will appear here after you click Predict.")
        self.export_hint_text.set(
            "Export will save the latest single-image prediction."
        )

    def _show_image_preview(self, image_path):
        try:
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((420, 380))
            self.preview_image = ImageTk.PhotoImage(image)
            self.image_label.config(image=self.preview_image, text="")
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to open image:\n{exc}")

    def _set_result_color(self, predicted_class):
        if predicted_class == "NORMAL":
            self.result_label.config(fg="#15803d")
        elif predicted_class == "PNEUMONIA":
            self.result_label.config(fg="#b91c1c")
        else:
            self.result_label.config(fg="#111827")

    def _set_detail_text(self, content):
        self.detail_box.config(state="normal")
        self.detail_box.delete("1.0", tk.END)
        self.detail_box.insert("1.0", content)
        self.detail_box.config(state="disabled")

    def run_prediction(self):
        if self.model is None:
            messagebox.showerror("Error", "Model is not loaded.")
            return

        if self.selected_image_path is None:
            messagebox.showwarning("Warning", "Please select an image first.")
            return

        try:
            result = predict_image(
                self.selected_image_path,
                model=self.model,
                device=self.device,
            )

            predicted_class = result["predicted_class"]
            confidence = result["confidence"]
            probabilities = result["probabilities"]

            self.last_result = result

            self.result_text.set(f"Prediction: {predicted_class}")
            self._set_result_color(predicted_class)
            self.confidence_text.set(f"Confidence: {confidence:.4f}")

            detail_text = (
                f"Image Path   : {result['image_path']}\n"
                f"Prediction   : {predicted_class}\n"
                f"Confidence   : {confidence:.4f}\n"
                f"NORMAL       : {probabilities['NORMAL']:.4f}\n"
                f"PNEUMONIA    : {probabilities['PNEUMONIA']:.4f}\n"
                f"Device       : {self.device}\n"
                f"Model Path   : {BEST_MODEL_PATH}"
            )
            self._set_detail_text(detail_text)

            self.export_hint_text.set(
                "Latest prediction is ready. Click Export Result to save it."
            )

            self.root.update_idletasks()

        except Exception as exc:
            messagebox.showerror("Error", f"Prediction failed:\n{exc}")

    def export_result(self):
        if self.last_result is None:
            messagebox.showwarning("Warning", "No prediction result to export yet.")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_name = Path(self.last_result["image_path"]).stem
        export_path = self.export_dir / f"{image_name}_{timestamp}.json"

        payload = {
            "image_path": self.last_result["image_path"],
            "predicted_class": self.last_result["predicted_class"],
            "confidence": round(self.last_result["confidence"], 6),
            "probabilities": {
                key: round(value, 6)
                for key, value in self.last_result["probabilities"].items()
            },
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "device": str(self.device),
            "model_path": str(BEST_MODEL_PATH),
        }

        try:
            with open(export_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)

            self.export_hint_text.set(f"Exported to: {export_path}")
            messagebox.showinfo("Export Success", f"Saved result to:\n{export_path}")
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to export result:\n{exc}")

def main():
    root = tk.Tk()
    PneumoniaApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()