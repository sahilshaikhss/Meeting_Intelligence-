import os
import queue
import time
import wave
import numpy as np
import pyaudiowpatch as pyaudio


def record_meeting_windows(
    output_wav_path: str,
    stop_flag_path: str = "stop.flag",
    mute_flag_path: str = "mute.flag",
    sample_rate: int = 16000,
    status_callback=None,
    chunk_size: int = 1024,
) -> None:
    """
    Captures dual-channel stereo audio (Left: Host Mic, Right: System Loopback)
    using independent non-blocking stream callbacks with safe frame alignment
    and stream health logging.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_wav_path)), exist_ok=True)
    p = pyaudio.PyAudio()
    mic_stream = None
    spk_stream = None

    mic_queue: queue.Queue[np.ndarray] = queue.Queue()
    spk_queue: queue.Queue[np.ndarray] = queue.Queue()
    callback_errors: list[str] = []
    last_mic_rx = time.monotonic()
    last_spk_rx = time.monotonic()

    try:
        mic_info = p.get_default_input_device_info()
        mic_rate = int(mic_info["defaultSampleRate"])
        mic_channels = max(1, int(mic_info["maxInputChannels"]))

        default_speakers = p.get_default_wasapi_loopback()
        spk_rate = int(default_speakers["defaultSampleRate"])
        spk_channels = max(1, int(default_speakers["maxInputChannels"]))

        print(f"[RECORDER] Mic: {mic_info['name']} ({mic_rate}Hz, ch={mic_channels})")
        print(f"[RECORDER] Loopback: {default_speakers['name']} ({spk_rate}Hz, ch={spk_channels})")

        def _resample_to_target(audio_1d: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
            if len(audio_1d) == 0:
                return np.array([], dtype=np.float64)
            if src_rate == dst_rate:
                return audio_1d.astype(np.float64)
            target_len = max(1, int(round(len(audio_1d) * dst_rate / src_rate)))
            return np.interp(
                np.linspace(0, len(audio_1d) - 1, target_len),
                np.arange(len(audio_1d)),
                audio_1d,
            )

        def _decode_mono(in_data: bytes | None, channels: int) -> np.ndarray:
            if not in_data:
                return np.array([], dtype=np.float64)
            samples = np.frombuffer(in_data, dtype=np.int16)
            usable = (len(samples) // channels) * channels
            if usable <= 0:
                return np.array([], dtype=np.float64)
            return samples[:usable].reshape(-1, channels).mean(axis=1)

        def mic_callback(in_data, frame_count, time_info, status):
            nonlocal last_mic_rx
            try:
                raw = _decode_mono(in_data, mic_channels)
                resampled = _resample_to_target(raw, mic_rate, sample_rate)
                muted = os.path.exists(mute_flag_path)
                if muted:
                    resampled = np.zeros_like(resampled)
                if status_callback is not None:
                    try:
                        rms = 0.0 if muted or len(raw) == 0 else float(np.sqrt(np.mean(np.square(raw / 32768.0))))
                        status_callback({"mic_level": min(1.0, rms), "muted": muted})
                    except Exception as status_exc:
                        callback_errors.append(f"status_callback: {status_exc}")
                if len(resampled) > 0:
                    last_mic_rx = time.monotonic()
                    mic_queue.put(resampled)
            except Exception as cb_exc:
                callback_errors.append(f"mic_callback: {cb_exc}")
            return (None, pyaudio.paContinue)

        def spk_callback(in_data, frame_count, time_info, status):
            nonlocal last_spk_rx
            try:
                raw = _decode_mono(in_data, spk_channels)
                resampled = _resample_to_target(raw, spk_rate, sample_rate)
                if len(resampled) > 0:
                    last_spk_rx = time.monotonic()
                    spk_queue.put(resampled)
            except Exception as cb_exc:
                callback_errors.append(f"spk_callback: {cb_exc}")
            return (None, pyaudio.paContinue)

        mic_stream = p.open(
            format=pyaudio.paInt16,
            channels=mic_channels,
            rate=mic_rate,
            input=True,
            input_device_index=mic_info["index"],
            frames_per_buffer=chunk_size,
            stream_callback=mic_callback,
        )

        spk_stream = p.open(
            format=pyaudio.paInt16,
            channels=spk_channels,
            rate=spk_rate,
            input=True,
            input_device_index=default_speakers["index"],
            frames_per_buffer=chunk_size,
            stream_callback=spk_callback,
        )

        mic_stream.start_stream()
        spk_stream.start_stream()

        mic_buf = np.array([], dtype=np.float64)
        spk_buf = np.array([], dtype=np.float64)
        frame_block = int(sample_rate * 0.1)  # Write every 100ms (1600 samples)
        start_mono = time.monotonic()
        last_health_log = start_mono
        warned_mic_idle = False
        warned_spk_idle = False

        with wave.open(output_wav_path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)

            while not os.path.exists(stop_flag_path):
                while not mic_queue.empty():
                    mic_buf = np.concatenate((mic_buf, mic_queue.get_nowait()))
                while not spk_queue.empty():
                    spk_buf = np.concatenate((spk_buf, spk_queue.get_nowait()))

                # Keep channels aligned when one stream is quiet
                if len(mic_buf) >= frame_block and len(spk_buf) < len(mic_buf):
                    spk_buf = np.concatenate(
                        (spk_buf, np.zeros(len(mic_buf) - len(spk_buf), dtype=np.float64))
                    )
                elif len(spk_buf) >= frame_block and len(mic_buf) < len(spk_buf):
                    mic_buf = np.concatenate(
                        (mic_buf, np.zeros(len(spk_buf) - len(mic_buf), dtype=np.float64))
                    )

                avail = min(len(mic_buf), len(spk_buf))
                if avail >= frame_block:
                    left = np.clip(mic_buf[:avail], -32768, 32767)
                    right = np.clip(spk_buf[:avail], -32768, 32767)
                    stereo = np.column_stack((left, right)).astype(np.int16)
                    wf.writeframes(stereo.tobytes())
                    mic_buf = mic_buf[avail:]
                    spk_buf = spk_buf[avail:]
                else:
                    time.sleep(0.02)

                now_mono = time.monotonic()
                if callback_errors:
                    print(f"[RECORDER CALLBACK WARN] {callback_errors.pop(0)}")

                if not warned_mic_idle and (now_mono - last_mic_rx) > 15.0:
                    warned_mic_idle = True
                    print(f"[RECORDER WARN] No mic frames for >15s at {now_mono - start_mono:.0f}s")
                elif (now_mono - last_mic_rx) <= 5.0:
                    warned_mic_idle = False

                if not warned_spk_idle and (now_mono - last_spk_rx) > 15.0:
                    warned_spk_idle = True
                    print(f"[RECORDER WARN] No loopback frames for >15s at {now_mono - start_mono:.0f}s")
                elif (now_mono - last_spk_rx) <= 5.0:
                    warned_spk_idle = False

                if (now_mono - last_health_log) >= 60.0:
                    last_health_log = now_mono
                    print(
                        f"[RECORDER HEARTBEAT] elapsed={now_mono - start_mono:.0f}s | "
                        f"mic_active={mic_stream.is_active()} | spk_active={spk_stream.is_active()}"
                    )

    except Exception as exc:
        print(f"[RECORDER ERROR] {exc}")
    finally:
        for stream in (mic_stream, spk_stream):
            if stream is not None:
                try:
                    if stream.is_active():
                        stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
        p.terminate()