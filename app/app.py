import threading
from queue import Empty, Full, Queue

import numpy as np
import sounddevice as sd
import customtkinter as ctk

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
    start_btn.configure(state="disabled")
    stop_btn.configure(state="normal")
    status.set("Noise cancellation on")
    open_audio()


def stop(message="Bypass: original microphone audio"):
    DENOISING.clear()
    start_btn.configure(state="normal")
    stop_btn.configure(state="disabled")
    status.set(message)


def on_close():
    STOP_EVENT.set()
    start_btn.configure(state="disabled")
    stop_btn.configure(state="disabled")
    if worker is not None and worker.is_alive():
        root.after(100, on_close)
    else:
        root.destroy()


# UI
ctk.set_appearance_mode("dark")          # "light", "dark", or "system"
ctk.set_default_color_theme("blue")      # "blue", "green", "dark-blue"

# UI
if __name__ == "__main__":
    root = ctk.CTk()
    root.title("U-Net Denoiser")
    root.geometry("400x260")
    root.resizable(False, False)

    title_font = ctk.CTkFont(family="Segoe UI", size=22, weight="bold")
    status_font = ctk.CTkFont(family="Segoe UI", size=12)

    ctk.CTkLabel(
        root,
        text="U-Net Denoiser",
        font=title_font,
    ).pack(pady=(30, 10))

    status = ctk.StringVar(value="Bypass: original microphone audio")

    ctk.CTkLabel(
        root,
        textvariable=status,
        font=status_font,
        wraplength=340,
        text_color=("gray20", "gray80"),
    ).pack(pady=10, padx=20)

    button_frame = ctk.CTkFrame(root, fg_color="transparent")
    button_frame.pack(pady=15)

    start_btn = ctk.CTkButton(
        button_frame,
        text="Start",
        width=160,
        height=36,
        corner_radius=8,
        fg_color="#2fa572",
        hover_color="#248a5e",
        command=start,
    )
    start_btn.pack(pady=6)

    stop_btn = ctk.CTkButton(
        button_frame,
        text="Stop",
        width=160,
        height=36,
        corner_radius=8,
        fg_color="gray40",
        hover_color="gray30",
        state="disabled",
        command=stop,
    )
    stop_btn.pack(pady=6)

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after_idle(open_audio)
    root.mainloop()