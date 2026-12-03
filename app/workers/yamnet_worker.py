"""One-shot YAMNet audio-event extraction for the separate TensorFlow runtime."""
from __future__ import annotations

import csv
import json
import sys
import wave
from pathlib import Path

import numpy as np
import tensorflow as tf


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: yamnet_worker.py MODEL_DIR WAV", file=sys.stderr)
        return 2
    model_dir, wav_path = Path(sys.argv[1]), Path(sys.argv[2])
    with wave.open(str(wav_path), "rb") as wav:
        channels, rate, frames = wav.getnchannels(), wav.getframerate(), wav.readframes(wav.getnframes())
    waveform = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        waveform = waveform.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        duration = len(waveform) / rate
        target_len = max(1, int(duration * 16000))
        waveform = np.interp(np.linspace(0, len(waveform) - 1, target_len), np.arange(len(waveform)), waveform).astype(np.float32)
        rate = 16000
    model = tf.saved_model.load(str(model_dir))
    outputs = model.signatures["serving_default"](waveform=tf.convert_to_tensor(waveform))
    scores = outputs["output_0"].numpy()
    labels_path = model_dir / "assets" / "yamnet_class_map.csv"
    labels = []
    with labels_path.open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            labels.append(row.get("display_name") or row.get("display_name_0") or row.get("mid") or "Неизвестный звук")
    # Keep time-local events instead of collapsing the whole recording into
    # one average vector. Adjacent detections of the same class are merged.
    frame_count = scores.shape[0]
    duration = len(waveform) / float(rate)
    hop = duration / frame_count if frame_count else duration
    candidates: list[dict] = []
    for frame_index, frame_scores in enumerate(scores):
        for class_index in np.argsort(frame_scores)[::-1][:3]:
            candidates.append({
                "label": labels[class_index] if class_index < len(labels) else str(class_index),
                "score": float(frame_scores[class_index]),
                "start_sec": frame_index * hop,
                "end_sec": min(duration, (frame_index + 1) * hop),
            })
    # Merge each class on its own timeline.  The top-three candidates for one
    # frame are interleaved by class, so comparing only the last global item
    # loses long/late events whenever another class appears between them.
    by_label: dict[str, list[dict]] = {}
    for event in candidates:
        by_label.setdefault(event["label"], []).append(event)
    merged: list[dict] = []
    for label_events in by_label.values():
        label_events.sort(key=lambda event: event["start_sec"])
        for event in label_events:
            previous = merged[-1] if merged and merged[-1]["label"] == event["label"] else None
            if previous and event["start_sec"] <= previous["end_sec"] + hop * 1.1:
                previous["end_sec"] = max(previous["end_sec"], event["end_sec"])
                previous["score"] = max(previous["score"], event["score"])
            else:
                merged.append(event)
    merged.sort(key=lambda event: event["start_sec"])
    result = [
        {"label": event["label"], "score": round(event["score"], 4),
         "start_sec": round(event["start_sec"], 2), "end_sec": round(event["end_sec"], 2)}
        for event in merged
    ]
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
