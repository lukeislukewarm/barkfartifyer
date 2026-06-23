import os
import sys
import tempfile
from collections import defaultdict

import numpy as np
import librosa
import soundfile as sf
from mido import MidiFile, tick2second
from pydub import AudioSegment
import streamlit as st


# ============================================================
# Presets
# ============================================================
# Roots:
# Bark = G4 = MIDI 67
# Fart = E3 = MIDI 52
# Bruh = E4 = MIDI 64
# Pluh = B3 = MIDI 59

PRESETS = {
    "BarkFart": {
        "high_file": "bark.mp3",
        "low_file": "fart.mp3",
        "high_root": 67,
        "low_root": 52,
        "high_name": "Bark",
        "low_name": "Fart",
        "normalize_low_pitch": True,
        "low_min": 40,  # E2
        "low_max": 64,  # E4
        "high_octave": 0,
        "low_octave": 0,
    },
    "Bruh": {
        "high_file": "bruh.mp3",
        "low_file": "bruh.mp3",
        "high_root": 64,
        "low_root": 64,
        "high_name": "Bruh High",
        "low_name": "Bruh Low",
        "normalize_low_pitch": False,
        "low_min": 36,
        "low_max": 84,
        "high_octave": 0,
        "low_octave": 0,
    },
    "Pluh": {
        "high_file": "pluh.mp3",
        "low_file": "pluh.mp3",
        "high_root": 59,
        "low_root": 59,
        "high_name": "Pluh High",
        "low_name": "Pluh Low",
        "normalize_low_pitch": False,
        "low_min": 36,
        "low_max": 84,
        "high_octave": 0,
        "low_octave": 0,
    },
    "Custom": {
        "high_file": "",
        "low_file": "",
        "high_root": 60,
        "low_root": 60,
        "high_name": "Custom High",
        "low_name": "Custom Low",
        "normalize_low_pitch": False,
        "low_min": 36,
        "low_max": 84,
        "high_octave": 0,
        "low_octave": 0,
    },
}


# ============================================================
# Utility
# ============================================================

def get_resource_path(relative_path: str) -> str:
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def midi_note_name(note: int) -> str:
    note = int(round(note))
    note = max(0, min(127, note))
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    octave = (note // 12) - 1
    return f"{names[note % 12]}{octave}"


def fold_note_into_range(note: int, low_note: int, high_note: int) -> int:
    note = int(note)
    low_note = int(low_note)
    high_note = int(high_note)

    if low_note > high_note:
        low_note, high_note = high_note, low_note

    while note < low_note:
        note += 12

    while note > high_note:
        note -= 12

    if note < low_note:
        note = low_note

    if note > high_note:
        note = high_note

    return note


def save_uploaded_to_temp(uploaded_file, suffix: str) -> str:
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp.write(uploaded_file.getbuffer())
    temp.close()
    return temp.name


def load_audio_sample(uploaded_file, fallback_filename: str, target_sr=None):
    temp_path = None

    try:
        if uploaded_file is not None:
            suffix = os.path.splitext(uploaded_file.name)[1] or ".wav"
            temp_path = save_uploaded_to_temp(uploaded_file, suffix)
            y, sr = librosa.load(temp_path, sr=target_sr, mono=True)
            return y.astype(np.float32), sr

        if fallback_filename:
            fallback_path = get_resource_path(fallback_filename)
            if os.path.exists(fallback_path):
                y, sr = librosa.load(fallback_path, sr=target_sr, mono=True)
                return y.astype(np.float32), sr

        raise FileNotFoundError(
            f"Missing sample file. Upload it in the browser, or put {fallback_filename!r} next to this Streamlit file."
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


# ============================================================
# MIDI helpers
# ============================================================

def build_tempo_map(mid):
    tempo_changes = [(0, 500000)]  # default 120 bpm

    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.type == "set_tempo":
                tempo_changes.append((abs_tick, msg.tempo))

    tempo_changes.sort(key=lambda x: x[0])

    cleaned = []
    for tick, tempo in tempo_changes:
        if cleaned and cleaned[-1][0] == tick:
            cleaned[-1] = (tick, tempo)
        else:
            cleaned.append((tick, tempo))

    return cleaned


def tick_to_seconds(abs_tick, tempo_map, ticks_per_beat):
    total = 0.0
    last_tick = 0
    current_tempo = tempo_map[0][1]

    for tick, tempo in tempo_map[1:]:
        if abs_tick < tick:
            break

        total += tick2second(tick - last_tick, ticks_per_beat, current_tempo)
        last_tick = tick
        current_tempo = tempo

    total += tick2second(abs_tick - last_tick, ticks_per_beat, current_tempo)
    return total


def extract_midi_events(uploaded_midi_file, ignore_drums=True):
    suffix = os.path.splitext(uploaded_midi_file.name)[1] or ".mid"
    midi_path = save_uploaded_to_temp(uploaded_midi_file, suffix)

    try:
        mid = MidiFile(midi_path)
        tempo_map = build_tempo_map(mid)

        events = []
        track_notes = defaultdict(list)

        for track_index, track in enumerate(mid.tracks):
            abs_tick = 0

            for msg in track:
                abs_tick += msg.time

                if msg.type == "note_on" and getattr(msg, "velocity", 0) > 0:
                    note = int(msg.note)
                    velocity = int(msg.velocity)
                    channel = getattr(msg, "channel", None)

                    if ignore_drums and channel == 9:
                        continue

                    sec = tick_to_seconds(abs_tick, tempo_map, mid.ticks_per_beat)

                    events.append({
                        "time": sec,
                        "note": note,
                        "velocity": velocity,
                        "track": track_index,
                        "channel": channel
                    })

                    track_notes[track_index].append(note)

        events.sort(key=lambda e: e["time"])
        return events, track_notes

    finally:
        if os.path.exists(midi_path):
            os.remove(midi_path)


def analyze_tracks(track_notes):
    stats = {}

    for track, notes in track_notes.items():
        if not notes:
            continue

        stats[track] = {
            "count": len(notes),
            "avg": float(sum(notes) / len(notes)),
            "low": min(notes),
            "high": max(notes)
        }

    return stats


def detect_track_split(track_stats, min_notes=20, min_avg_gap=8.0):
    usable = {
        t: s for t, s in track_stats.items()
        if s["count"] >= min_notes
    }

    if len(usable) < 2:
        return None

    avgs = [s["avg"] for s in usable.values()]
    lowest = min(avgs)
    highest = max(avgs)

    if highest - lowest < min_avg_gap:
        return None

    midpoint = (lowest + highest) / 2.0

    assignment = {}
    for track, stat in usable.items():
        assignment[track] = "high" if stat["avg"] >= midpoint else "low"

    return assignment


# ============================================================
# Assignment modes
# ============================================================

def assign_fixed_split(events, split_note):
    assignments = {}

    for i, e in enumerate(events):
        assignments[i] = "high" if e["note"] >= split_note else "low"

    return assignments


def group_by_onset(events, window=0.045):
    groups = defaultdict(list)

    for i, e in enumerate(events):
        bucket = round(e["time"] / window)
        groups[bucket].append(i)

    return groups


def assign_highest_note(events, split_note, onset_window):
    assignments = {}
    groups = group_by_onset(events, onset_window)

    for _, idxs in groups.items():
        if len(idxs) == 1:
            i = idxs[0]
            assignments[i] = "high" if events[i]["note"] >= split_note else "low"
            continue

        max_note = max(events[i]["note"] for i in idxs)

        for i in idxs:
            assignments[i] = "high" if events[i]["note"] == max_note else "low"

    return assignments


def assign_largest_gap(events, split_note, gap_threshold, onset_window):
    assignments = {}
    groups = group_by_onset(events, onset_window)

    for _, idxs in groups.items():
        if len(idxs) == 1:
            i = idxs[0]
            assignments[i] = "high" if events[i]["note"] >= split_note else "low"
            continue

        sorted_idxs = sorted(idxs, key=lambda i: events[i]["note"])
        sorted_notes = [events[i]["note"] for i in sorted_idxs]

        gaps = []
        for j in range(len(sorted_notes) - 1):
            gaps.append(sorted_notes[j + 1] - sorted_notes[j])

        biggest_gap = max(gaps)
        gap_index = gaps.index(biggest_gap)

        if biggest_gap >= gap_threshold:
            for pos, i in enumerate(sorted_idxs):
                assignments[i] = "low" if pos <= gap_index else "high"
        else:
            for i in sorted_idxs:
                assignments[i] = "high" if events[i]["note"] >= split_note else "low"

    return assignments


def assign_track_detection(events, track_stats, split_note):
    track_assignment = detect_track_split(track_stats)

    if track_assignment is None:
        return assign_fixed_split(events, split_note), False

    assignments = {}

    for i, e in enumerate(events):
        if e["track"] in track_assignment:
            assignments[i] = track_assignment[e["track"]]
        else:
            assignments[i] = "high" if e["note"] >= split_note else "low"

    return assignments, True


def assign_smart_auto(events, track_stats, split_note, gap_threshold, onset_window):
    track_assignment = detect_track_split(track_stats)

    if track_assignment is not None:
        assignments = {}

        for i, e in enumerate(events):
            if e["track"] in track_assignment:
                assignments[i] = track_assignment[e["track"]]
            else:
                assignments[i] = "high" if e["note"] >= split_note else "low"

        return assignments, "Smart Auto used track detection."

    return (
        assign_largest_gap(events, split_note, gap_threshold, onset_window),
        "Smart Auto used largest-gap detection."
    )


# ============================================================
# Render
# ============================================================

def render_audio(
    midi_file,
    high_upload,
    low_upload,
    preset_name,
    mode,
    split_note,
    high_root,
    low_root,
    high_octave,
    low_octave,
    low_pitch_normalize,
    low_min_note,
    low_max_note,
    gap_threshold,
    onset_window,
    high_volume,
    low_volume,
    velocity_sensitive,
    normalize_output,
    ignore_drums,
    chaos,
    reverse_high,
    reverse_low,
    pitch_engine,
    export_format,
    bitrate,
    progress=None,
    log_placeholder=None,
):
    logs = []

    def log(text):
        logs.append(str(text))
        if log_placeholder is not None:
            log_placeholder.text("\n".join(logs[-35:]))

    def set_progress(value):
        if progress is not None:
            progress.progress(max(0.0, min(1.0, float(value))))

    preset = PRESETS[preset_name]

    log("starting conversion...")
    log(f"preset: {preset_name}")
    log(f"mode: {mode}")
    log(f"pitch engine: {pitch_engine}")
    log(f"high sample: {preset['high_name']} root {high_root} ({midi_note_name(high_root)})")
    log(f"low sample: {preset['low_name']} root {low_root} ({midi_note_name(low_root)})")

    ffmpeg_path = get_resource_path("ffmpeg.exe")
    ffprobe_path = get_resource_path("ffprobe.exe")

    if os.path.exists(ffmpeg_path):
        AudioSegment.converter = ffmpeg_path

    if os.path.exists(ffprobe_path):
        AudioSegment.ffprobe = ffprobe_path

    log("loading samples...")

    high_audio, sr_high = load_audio_sample(
        high_upload,
        preset["high_file"],
        target_sr=None
    )

    low_audio, sr_low = load_audio_sample(
        low_upload,
        preset["low_file"],
        target_sr=sr_high
    )

    sr = sr_high

    high_audio = high_audio.astype(np.float32)
    low_audio = low_audio.astype(np.float32)

    if reverse_high:
        high_audio = high_audio[::-1]

    if reverse_low:
        low_audio = low_audio[::-1]

    log("reading midi...")

    events, track_notes = extract_midi_events(
        midi_file,
        ignore_drums=ignore_drums
    )

    if not events:
        raise ValueError("No MIDI note events found.")

    track_stats = analyze_tracks(track_notes)

    log("track analysis:")
    for track, stat in sorted(track_stats.items()):
        log(
            f"track {track}: notes={stat['count']}, "
            f"low={stat['low']}({midi_note_name(stat['low'])}), "
            f"high={stat['high']}({midi_note_name(stat['high'])}), "
            f"avg={stat['avg']:.1f}"
        )

    log("assigning high/low roles...")

    if mode == "Smart Auto":
        assignments, reason = assign_smart_auto(
            events,
            track_stats,
            split_note,
            gap_threshold,
            onset_window
        )
        log(reason)

    elif mode == "Track Detection":
        assignments, used_tracks = assign_track_detection(
            events,
            track_stats,
            split_note
        )

        if used_tracks:
            log("track detection used.")
        else:
            log("track detection failed; used fixed split fallback.")

    elif mode == "Largest Gap":
        assignments = assign_largest_gap(
            events,
            split_note,
            gap_threshold,
            onset_window
        )
        log("largest gap detection used.")

    elif mode == "Highest Note":
        assignments = assign_highest_note(
            events,
            split_note,
            onset_window
        )
        log("highest-note detection used.")

    else:
        assignments = assign_fixed_split(events, split_note)
        log("fixed split used.")

    high_count = sum(1 for v in assignments.values() if v == "high")
    low_count = sum(1 for v in assignments.values() if v == "low")

    log(f"{preset['high_name']} notes: {high_count}")
    log(f"{preset['low_name']} notes: {low_count}")

    log("rendering audio...")

    total_seconds = max(e["time"] for e in events) + 8
    final_output = np.zeros(int(total_seconds * sr), dtype=np.float32)

    pitch_cache = {}

    def ensure_length(arr, needed_len):
        if needed_len < len(arr):
            return arr

        new_len = needed_len + sr * 2
        new_arr = np.zeros(new_len, dtype=np.float32)
        new_arr[:len(arr)] = arr
        return new_arr

    for i, e in enumerate(events):
        role = assignments.get(i, "low")
        original_note = int(e["note"])
        effective_note = original_note

        if role == "high":
            source = high_audio
            root_note = high_root
            volume = high_volume
            octave_shift = high_octave * 12
            reverse_flag = reverse_high

        else:
            source = low_audio
            root_note = low_root
            volume = low_volume
            octave_shift = low_octave * 12
            reverse_flag = reverse_low

            if low_pitch_normalize:
                effective_note = fold_note_into_range(
                    original_note,
                    low_min_note,
                    low_max_note
                )

        steps = float(effective_note - root_note + octave_shift)

        if chaos:
            steps += np.random.uniform(-1.5, 1.5)

        cache_key = (
            preset_name,
            role,
            round(steps, 3),
            reverse_flag,
            low_pitch_normalize,
            low_min_note,
            low_max_note,
            pitch_engine
        )

        if cache_key not in pitch_cache:
            if pitch_engine == "True Transpose":
                shifted = librosa.effects.pitch_shift(
                    source,
                    sr=sr,
                    n_steps=steps
                ).astype(np.float32)

            else:
                rate = 2.0 ** (steps / 12.0)

                target_sr = int(round(sr / rate))
                target_sr = max(1000, target_sr)

                shifted = librosa.resample(
                    source,
                    orig_sr=sr,
                    target_sr=target_sr
                ).astype(np.float32)

            pitch_cache[cache_key] = shifted

        shifted_sound = pitch_cache[cache_key].copy()

        if velocity_sensitive:
            velocity_scale = max(0.0, min(e["velocity"], 127)) / 127.0
            shifted_sound *= velocity_scale

        shifted_sound *= volume

        start = int(e["time"] * sr)
        end = start + len(shifted_sound)

        final_output = ensure_length(final_output, end)

        final_output[start:end] += shifted_sound

        if i % 100 == 0:
            set_progress(i / len(events))

    set_progress(0.95)

    if normalize_output:
        peak = np.max(np.abs(final_output))

        if peak > 0:
            final_output = final_output / peak * 0.95

    log(f"exporting {export_format}...")

    if export_format == "wav":
        temp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_out.close()

        sf.write(temp_out.name, final_output, sr)

        with open(temp_out.name, "rb") as f:
            output_bytes = f.read()

        os.remove(temp_out.name)

        filename = "barkfartifyer_output.wav"
        mime = "audio/wav"

    else:
        temp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_wav.close()

        temp_mp3 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        temp_mp3.close()

        sf.write(temp_wav.name, final_output, sr)

        AudioSegment.from_wav(temp_wav.name).export(
            temp_mp3.name,
            format="mp3",
            bitrate=f"{bitrate}k"
        )

        with open(temp_mp3.name, "rb") as f:
            output_bytes = f.read()

        os.remove(temp_wav.name)
        os.remove(temp_mp3.name)

        filename = "barkfartifyer_output.mp3"
        mime = "audio/mpeg"

    set_progress(1.0)
    log("done.")

    return output_bytes, filename, mime, logs


# ============================================================
# Streamlit UI
# ============================================================

st.set_page_config(
    page_title="BarkFartifyer Deluxe Presets",
    page_icon="🐶",
    layout="wide"
)

st.title("🐶💨 BarkFartifyer Deluxe Presets")
st.caption("Browser version of the same preset app.")

with st.sidebar:
    st.header("Files")

    midi_file = st.file_uploader(
        "MIDI File",
        type=["mid", "midi"]
    )

    preset_name = st.selectbox(
        "Sound Preset",
        list(PRESETS.keys()),
        index=0
    )

    preset = PRESETS[preset_name]

    st.info(
        f"{preset_name} preset\n\n"
        f"High: {preset['high_name']} root {preset['high_root']} ({midi_note_name(preset['high_root'])})\n\n"
        f"Low: {preset['low_name']} root {preset['low_root']} ({midi_note_name(preset['low_root'])})"
    )

    high_upload = st.file_uploader(
        f"High Sample ({preset['high_name']})",
        type=["mp3", "wav", "ogg", "flac"],
        key=f"high_{preset_name}"
    )

    low_upload = st.file_uploader(
        f"Low Sample ({preset['low_name']})",
        type=["mp3", "wav", "ogg", "flac"],
        key=f"low_{preset_name}"
    )

    st.caption(
        "For presets, you can either upload samples here or put the matching files next to this app."
    )

left, middle, right = st.columns(3)

with left:
    st.subheader("Detection Mode")

    mode = st.selectbox(
        "Detection Mode",
        ["Smart Auto", "Track Detection", "Largest Gap", "Highest Note", "Fixed Split"],
        index=0
    )

    split_note = st.slider(
        f"Split Note: {midi_note_name(60)}",
        30,
        90,
        60
    )
    st.caption(f"Split Note: {split_note} ({midi_note_name(split_note)})")

    gap_threshold = st.slider(
        "Largest Gap Threshold",
        5,
        24,
        12
    )

    onset_ms = st.slider(
        "Chord Grouping Window",
        10,
        100,
        45
    )
    st.caption(f"{onset_ms} ms")

with middle:
    st.subheader("Pitch Settings")

    high_root = st.slider(
        f"{preset['high_name']} Root Note",
        24,
        100,
        preset["high_root"]
    )
    st.caption(f"{high_root} ({midi_note_name(high_root)})")

    low_root = st.slider(
        f"{preset['low_name']} Root Note",
        24,
        100,
        preset["low_root"]
    )
    st.caption(f"{low_root} ({midi_note_name(low_root)})")

    high_octave = st.slider(
        f"{preset['high_name']} Octave Shift",
        -3,
        3,
        preset["high_octave"]
    )

    low_octave = st.slider(
        f"{preset['low_name']} Octave Shift",
        -3,
        3,
        preset["low_octave"]
    )

    low_pitch_normalize = st.checkbox(
        "Normalize Low Sample Pitch Range",
        value=preset["normalize_low_pitch"]
    )

    low_min_note = st.slider(
        "Low Sample Normalize Min",
        24,
        84,
        preset["low_min"]
    )
    st.caption(f"Min: {low_min_note} ({midi_note_name(low_min_note)})")

    low_max_note = st.slider(
        "Low Sample Normalize Max",
        24,
        96,
        preset["low_max"]
    )
    st.caption(f"Max: {low_max_note} ({midi_note_name(low_max_note)})")

with right:
    st.subheader("Sound Controls")

    high_volume = st.slider(
        f"{preset['high_name']} Volume",
        0.0,
        2.5,
        1.0,
        0.01
    )

    low_volume = st.slider(
        f"{preset['low_name']} Volume",
        0.0,
        2.5,
        1.0,
        0.01
    )

    st.subheader("Options")

    velocity_sensitive = st.checkbox("Velocity Sensitive", value=True)
    normalize_output = st.checkbox("Normalize Output Volume", value=True)
    ignore_drums = st.checkbox("Ignore Drum Channel", value=True)
    chaos = st.checkbox("Chaos Mode: random pitch wobble", value=False)
    reverse_high = st.checkbox("Reverse High Sample", value=False)
    reverse_low = st.checkbox("Reverse Low Sample", value=False)

    st.subheader("Pitch Engine")

    pitch_engine = st.selectbox(
        "Pitch Engine",
        ["True Transpose", "Old Resample"],
        index=0
    )

    st.caption("True Transpose keeps each sample the same length. Old Resample changes speed.")

    st.subheader("Export")

    export_format = st.selectbox(
        "Export Format",
        ["mp3", "wav"],
        index=0
    )

    bitrate = st.selectbox(
        "MP3 Bitrate",
        ["128", "192", "256", "320"],
        index=3
    )

st.divider()

progress = st.progress(0.0)
log_placeholder = st.empty()

convert = st.button("CONVERT", type="primary", use_container_width=True)

if convert:
    if midi_file is None:
        st.error("Upload a MIDI file first.")
    else:
        try:
            output_bytes, filename, mime, logs = render_audio(
                midi_file=midi_file,
                high_upload=high_upload,
                low_upload=low_upload,
                preset_name=preset_name,
                mode=mode,
                split_note=split_note,
                high_root=high_root,
                low_root=low_root,
                high_octave=high_octave,
                low_octave=low_octave,
                low_pitch_normalize=low_pitch_normalize,
                low_min_note=low_min_note,
                low_max_note=low_max_note,
                gap_threshold=gap_threshold,
                onset_window=onset_ms / 1000.0,
                high_volume=high_volume,
                low_volume=low_volume,
                velocity_sensitive=velocity_sensitive,
                normalize_output=normalize_output,
                ignore_drums=ignore_drums,
                chaos=chaos,
                reverse_high=reverse_high,
                reverse_low=reverse_low,
                pitch_engine=pitch_engine,
                export_format=export_format,
                bitrate=bitrate,
                progress=progress,
                log_placeholder=log_placeholder
            )

            st.success("Done.")
            st.audio(output_bytes, format=mime)

            st.download_button(
                "Download Output",
                data=output_bytes,
                file_name=filename,
                mime=mime,
                use_container_width=True
            )

            with st.expander("Full log"):
                st.text("\n".join(logs))

        except Exception as e:
            st.error(str(e))
