# train.py
import argparse
import tensorflow as tf
from model import FaceMaskDetector

def main():
    ap = argparse.ArgumentParser(description="Train Face Mask Detector CNN")
    ap.add_argument("--data", default="dataset", help="dataset dir with with_mask/ without_mask")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="mask_detection_model.h5")
    args = ap.parse_args()

    detector = FaceMaskDetector()
    model = detector.build(lr=args.lr)

    train_gen, val_gen = detector.make_generators(args.data, batch_size=args.batch)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(args.out, save_best_only=True,
                                           monitor="val_accuracy", mode="max", verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=3, min_lr=1e-5, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7,
                                         restore_best_weights=True, verbose=1),
    ]

    model.fit(train_gen, validation_data=val_gen,
              epochs=args.epochs, callbacks=callbacks, verbose=1)

    # save final (best already saved via checkpoint)
    detector.save(args.out)
    print(f"Training complete. Model saved to {args.out}")

if __name__ == "__main__":
    main()
