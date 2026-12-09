import threading
from queue import Empty, Full, Queue

import numpy as np
import sounddevice as sd
import tkinter as tk

from config import SR, CHUNK_DURATION, HOP_SAMPLES
from inference import denoise_audio


SAMPLES_NEEDED = int(SR * CHUNK_DURATION)
DENOISING = threading.Event()   # Start enables the model, Stop enables bypass.
STOP_EVENT = threading.Event()  # Closing the window stops the audio streams.
worker = None


def setup_vbcable():
    for idx, dev in enumerate(sd.query_devices()):
        if "cable input" in dev["name"].lower() and dev["max_output_channels"] > 0:
            return idx
    raise RuntimeError("VB-CABLE not found")


def microphone_stream(captured):
    mic_id = sd.default.device[0]
    if "cable output" in sd.query_devices(mic_id, "input")["name"].lower():
        raise ValueError("Select your physical microphone as the default input to avoid feedback.")

    gap = False

    def capture(indata, frames, time_info, stream_status):
        nonlocal gap
        try:
            captured.put_nowait((indata[:, 0].copy(), gap or stream_status.input_overflow))
            gap = False
        except Full:
            gap = True  # Start a fresh model window after a dropped block.

    return sd.InputStream(device=mic_id, samplerate=SR, channels=1, dtype="float32", blocksize=HOP_SAMPLES, callback=capture)


def play_audio(audio, output):
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    output.write(np.clip(audio, -1.0, 1.0).reshape(-1, 1))


def audio_pipeline():
    captured = Queue(maxsize=4)
    history = np.empty(0, dtype=np.float32)

    try:
        cable_id = setup_vbcable()
        with microphone_stream(captured), sd.OutputStream(device=cable_id, samplerate=SR, channels=1, dtype="float32") as output:
            while not STOP_EVENT.is_set():
                try:
                    audio, gap = captured.get(timeout=0.1)
                except Empty:
                    continue

                if gap:
                    history = np.empty(0, dtype=np.float32)
                history = np.concatenate((history, audio))[-SAMPLES_NEEDED:]

                if DENOISING.is_set() and len(history) == SAMPLES_NEEDED:
                    cleaned = denoise_audio(history)
                    if DENOISING.is_set():
                        audio = cleaned[-len(audio):]

                if not STOP_EVENT.is_set():
                    play_audio(audio, output)

    except Exception as exc:
        if not STOP_EVENT.is_set():
            root.after(0, stop, f"Error: {exc}")


def open_audio():
    global worker
    if worker is None or not worker.is_alive():
        worker = threading.Thread(target=audio_pipeline)
        worker.start()


def start():
    DENOISING.set()
    start_btn.config(state="disabled")
    stop_btn.config(state="normal")
    status.set("Noise cancellation on")
    open_audio()


def stop(message="Bypass: original microphone audio"):
    DENOISING.clear()
    start_btn.config(state="normal")
    stop_btn.config(state="disabled")
    status.set(message)


def on_close():
    STOP_EVENT.set()
    start_btn.config(state="disabled")
    stop_btn.config(state="disabled")
    if worker is not None and worker.is_alive():
        root.after(100, on_close)
    else:
        root.destroy()


#
if __name__ == "__main__":
    root = tk.Tk()
    root.title("U-Net Denoiser")
    root.geometry("400x240")
    root.resizable(False, False)

    tk.Label(
        root,
        text="U-Net Denoiser",
        font=("Segoe UI", 20, "bold"),
    ).pack(pady=20)

    status = tk.StringVar(value="Bypass: original microphone audio")

    tk.Label(
        root,
        textvariable=status,
        font=("Segoe UI", 10),
        wraplength=360,
    ).pack(pady=10)

    start_btn = tk.Button(root, text="Start", width=20, command=start)
    start_btn.pack(pady=5)

    stop_btn = tk.Button(
        root,
        text="Stop",
        width=20,
        command=stop,
        state="disabled",
    )
    stop_btn.pack(pady=5)

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after_idle(open_audio)
    root.mainloop()