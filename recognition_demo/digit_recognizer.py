#!/usr/bin/env python3
"""Handwritten digit recognizer.

Usage:
    python digit_recognizer.py --demo            # train, then test on simulated handwriting
    python digit_recognizer.py --draw            # open a window, draw a digit with the mouse
    python digit_recognizer.py --image path.png  # recognize a digit from an image file

The model is a small neural network (MLP) trained on scikit-learn's built-in
8x8 handwritten digits dataset, so no internet access is required.
"""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import joblib

MODEL_PATH = Path(__file__).resolve().parent / "digit_model.joblib"
CANVAS_SIZE = 280      # size of the drawing canvas in pixels
WORK_SIZE = 64         # intermediate resolution used while thickening strokes
DILATE_FRACTION = 0.05  # stroke thickening, as a fraction of the digit size


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model():
    """Train an SVM and return (model, test_accuracy).

    Every training image goes through the same preprocessing that a user's
    drawing will go through, so training and real use see the same kind of
    input. This matters a lot: a model trained on the raw 8x8 pixels was
    brittle when given real drawings.
    """
    digits = load_digits()
    features, labels = [], []
    for image8, label in zip(digits.images, digits.target):
        # Turn the 8x8 pixels (0..16, bright = ink) into a dark-ink-on-white
        # picture and enlarge it, as if it had been drawn on a canvas.
        ink = (255 - image8 / 16.0 * 255).astype(np.uint8)
        enlarged = Image.fromarray(ink).resize((64, 64), Image.BICUBIC)
        vector = preprocess(enlarged)
        if vector is not None:
            features.append(vector[0])
            labels.append(label)

    X = np.array(features)
    y = np.array(labels)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Calibration adds reliable probability estimates for the confidence display.
    model = CalibratedClassifierCV(
        SVC(kernel="rbf", gamma=0.02, C=10), method="sigmoid", cv=5, ensemble=False
    )
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    return model, accuracy


def load_or_train_model():
    """Load a cached model from disk, or train and cache a new one."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    model, accuracy = train_model()
    print(f"Trained model. Held-out test accuracy: {accuracy:.1%}")
    joblib.dump(model, MODEL_PATH)
    return model


# ---------------------------------------------------------------------------
# Preprocessing: turn any drawing into the 8x8 format the model was trained on
# ---------------------------------------------------------------------------
def preprocess(image):
    """Convert a PIL image to a (1, 64) feature vector, or None if it is blank.

    Steps:
      1. Convert to grayscale and make sure the strokes are bright on a dark
         background (the dataset convention). Light backgrounds are inverted.
      2. Crop to the bounding box of the strokes and pad to a square so that
         the digit's position and size on the canvas do not matter.
      3. Slightly thicken the strokes. Mouse strokes are thin relative to the
         training digits, and this raised accuracy on simulated drawings
         from about 85% to about 98%.
      4. Shrink the square to fill the whole 8x8 grid. The training digits
         are size-normalized to fill the grid, so adding a margin here
         makes recognition much worse (measured: ~97% vs ~22%).
    """
    gray = np.asarray(image.convert("L"), dtype=np.float64)

    # Decide the polarity by looking at the image border (assumed background).
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if border.mean() > 127:
        gray = 255.0 - gray

    # Remove the background level so only the strokes remain.
    gray = gray - gray.min()
    if gray.max() < 1:
        return None
    gray = gray / gray.max() * 255.0

    # Bounding box of the strokes.
    ys, xs = np.where(gray > 0.25 * 255.0)
    if len(xs) == 0:
        return None
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Pad to a square so the aspect ratio is preserved when resizing.
    h, w = crop.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.float64)
    square[(side - h) // 2:(side - h) // 2 + h,
           (side - w) // 2:(side - w) // 2 + w] = crop

    # Work at a fixed medium resolution so the thickening step stays fast.
    work = Image.fromarray(square.astype(np.uint8)).resize((WORK_SIZE, WORK_SIZE), Image.BOX)
    kernel = int(WORK_SIZE * DILATE_FRACTION) * 2 + 1  # must be odd
    if kernel > 1:
        work = work.filter(ImageFilter.MaxFilter(kernel))
    small = work.resize((8, 8), Image.BOX)
    grid = np.asarray(small, dtype=np.float64)

    # Stretch contrast to the full range, then scale to 0..1.
    if grid.max() > 0:
        grid = grid / grid.max()
    return grid.reshape(1, 64)


def predict(model, image):
    """Return (digit, probabilities) for a PIL image, or (None, None) if blank."""
    features = preprocess(image)
    if features is None:
        return None, None
    probabilities = model.predict_proba(features)[0]
    return int(np.argmax(probabilities)), probabilities


# ---------------------------------------------------------------------------
# Simulated handwriting (used by --demo, since there is no mouse in a script)
# ---------------------------------------------------------------------------
# Rough stroke paths for each digit in a unit square, (x, y) with y pointing down.
STROKES = {
    0: [(0.5, 0.08), (0.2, 0.25), (0.15, 0.5), (0.2, 0.75), (0.5, 0.92),
        (0.8, 0.75), (0.85, 0.5), (0.8, 0.25), (0.5, 0.08)],
    1: [(0.35, 0.25), (0.55, 0.08), (0.55, 0.92)],
    2: [(0.2, 0.28), (0.4, 0.1), (0.7, 0.15), (0.78, 0.35), (0.2, 0.9), (0.85, 0.9)],
    3: [(0.2, 0.15), (0.7, 0.12), (0.78, 0.3), (0.45, 0.48), (0.8, 0.65),
        (0.72, 0.88), (0.2, 0.88)],
    4: [(0.65, 0.92), (0.65, 0.08), (0.15, 0.65), (0.9, 0.65)],
    5: [(0.78, 0.1), (0.28, 0.1), (0.22, 0.48), (0.6, 0.42), (0.8, 0.62),
        (0.65, 0.88), (0.2, 0.85)],
    6: [(0.7, 0.1), (0.35, 0.35), (0.2, 0.65), (0.35, 0.9), (0.65, 0.88),
        (0.78, 0.65), (0.55, 0.5), (0.25, 0.62)],
    7: [(0.18, 0.12), (0.82, 0.12), (0.42, 0.92)],
    8: [(0.5, 0.5), (0.25, 0.3), (0.5, 0.08), (0.75, 0.3), (0.5, 0.5),
        (0.22, 0.72), (0.5, 0.93), (0.78, 0.72), (0.5, 0.5)],
    9: [(0.75, 0.4), (0.5, 0.1), (0.25, 0.3), (0.45, 0.52), (0.75, 0.4), (0.7, 0.92)],
}


def draw_simulated_digit(digit, rng):
    """Draw a digit with randomly jittered strokes on a white canvas."""
    image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "white")
    pen = ImageDraw.Draw(image)

    # Random scale and offset, like a person drawing at different sizes/places.
    scale = rng.uniform(0.55, 0.85) * CANVAS_SIZE
    offset_x = rng.uniform(0.05, 0.95) * CANVAS_SIZE - scale / 2
    offset_y = rng.uniform(0.05, 0.95) * CANVAS_SIZE - scale / 2
    offset_x = min(max(offset_x, 8), CANVAS_SIZE - scale - 8)
    offset_y = min(max(offset_y, 8), CANVAS_SIZE - scale - 8)
    width = rng.randint(10, 18)

    points = [
        (offset_x + (x + rng.uniform(-0.04, 0.04)) * scale,
         offset_y + (y + rng.uniform(-0.04, 0.04)) * scale)
        for x, y in STROKES[digit]
    ]
    pen.line(points, fill="black", width=width, joint="curve")
    for px, py in points:  # round the corners
        pen.ellipse([px - width / 2, py - width / 2, px + width / 2, py + width / 2],
                    fill="black")
    return image


def run_demo(model):
    """Evaluate the model on simulated handwriting and save a preview image."""
    rng = random.Random(7)
    samples_per_digit = 30
    correct = 0
    total = 0
    per_digit = {d: 0 for d in range(10)}
    preview = []  # (image, true_digit, predicted_digit)

    for digit in range(10):
        for i in range(samples_per_digit):
            image = draw_simulated_digit(digit, rng)
            predicted, _ = predict(model, image)
            total += 1
            if predicted == digit:
                correct += 1
                per_digit[digit] += 1
            if i < 2:
                preview.append((image, digit, predicted))

    print(f"\nSimulated handwriting accuracy: {correct}/{total} = {correct / total:.1%}")
    print("Per-digit accuracy:")
    for digit in range(10):
        print(f"  {digit}: {per_digit[digit]}/{samples_per_digit}")

    # Build a contact sheet: 5 columns x 4 rows, each tile labelled.
    tile, label_h, cols = 140, 22, 5
    rows = (len(preview) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)), "white")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (image, truth, predicted) in enumerate(preview):
        col, row = index % cols, index // cols
        x, y = col * tile, row * (tile + label_h)
        sheet.paste(image.resize((tile, tile), Image.LANCZOS), (x, y))
        ok = predicted == truth
        pen.text((x + 6, y + tile + 5), f"true {truth} -> pred {predicted}",
                 fill=(20, 130, 60) if ok else (200, 40, 40), font=font)
        pen.rectangle([x, y, x + tile - 1, y + tile - 1], outline=(180, 180, 180))
    out_path = Path(__file__).resolve().parent / "recognition_demo.png"
    sheet.save(out_path)
    print(f"\nSaved preview image: {out_path}")


# ---------------------------------------------------------------------------
# Interactive drawing window (needs a display, so run this on your own computer)
# ---------------------------------------------------------------------------
def run_drawing_app(model):
    """Open a small window where you can draw a digit with the mouse."""
    import tkinter as tk

    root = tk.Tk()
    root.title("Handwritten Digit Recognizer")

    canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE,
                       bg="white", cursor="crosshair")
    canvas.grid(row=0, column=0, columnspan=2, padx=10, pady=10)

    # A mirror image that we draw on in parallel, so we can feed it to the model.
    mirror = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "white")
    mirror_pen = ImageDraw.Draw(mirror)
    result_var = tk.StringVar(value="Draw a digit, then release the mouse")
    last = {"x": None, "y": None}
    brush = 16

    def on_press(event):
        last["x"], last["y"] = event.x, event.y

    def on_drag(event):
        if last["x"] is None:
            return
        canvas.create_line(last["x"], last["y"], event.x, event.y,
                           width=brush, capstyle=tk.ROUND, fill="black")
        mirror_pen.line([last["x"], last["y"], event.x, event.y],
                        fill="black", width=brush)
        r = brush / 2
        mirror_pen.ellipse([event.x - r, event.y - r, event.x + r, event.y + r],
                           fill="black")
        last["x"], last["y"] = event.x, event.y

    def on_release(_event):
        last["x"], last["y"] = None, None
        digit, probabilities = predict(model, mirror)
        if digit is None:
            result_var.set("Nothing drawn yet")
        else:
            result_var.set(f"Prediction: {digit}  ({probabilities[digit]:.0%} confident)")

    def clear():
        canvas.delete("all")
        mirror_pen.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill="white")
        result_var.set("Draw a digit, then release the mouse")

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)

    tk.Label(root, textvariable=result_var, font=("Helvetica", 16)).grid(
        row=1, column=0, padx=10, pady=(0, 10), sticky="w")
    tk.Button(root, text="Clear", command=clear).grid(
        row=1, column=1, padx=10, pady=(0, 10), sticky="e")

    root.mainloop()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Handwritten digit recognizer")
    parser.add_argument("--demo", action="store_true",
                        help="test on simulated handwriting and save a preview image")
    parser.add_argument("--draw", action="store_true",
                        help="open a window to draw a digit with the mouse")
    parser.add_argument("--image", type=str,
                        help="recognize the digit in an image file")
    parser.add_argument("--retrain", action="store_true",
                        help="ignore the cached model and train again")
    args = parser.parse_args()

    if args.retrain and MODEL_PATH.exists():
        MODEL_PATH.unlink()
    model = load_or_train_model()

    if args.image:
        digit, probabilities = predict(model, Image.open(args.image))
        if digit is None:
            print("The image looks blank.")
        else:
            print(f"Prediction: {digit} (confidence {probabilities[digit]:.1%})")
    elif args.draw:
        run_drawing_app(model)
    else:
        run_demo(model)


if __name__ == "__main__":
    main()
