from datetime import datetime
from pathlib import Path
import subprocess

import urllib.request
import urllib.parse
import json

import sounddevice as sd
import soundfile as sf
import numpy as np

from faster_whisper import WhisperModel

# ----------------------------- Settings -----------------------------

SAMPLE_RATE = 44100
CHANNELS = 1
MAX_FILES = 5

SAVE_FOLDER = Path("recordings")
SAVE_FOLDER.mkdir(exist_ok=True)


# ----------------------------- Language Options -----------------------------

LANGUAGES = {
    "1": "English",
    "2": "Spanish",
    "3": "French",
    "4": "German",
    "5": "Italian",
    "6": "Chinese",
    "7": "Russian",
    "8": "Japanese",
    "9": "Korean",
}


LANGUAGE_CODES = {
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Chinese": "zh",
    "Russian": "ru",
    "Japanese": "ja",
    "Korean": "ko",
}


# ----------------------------- macOS Voice Options -----------------------------

VOICE_NAMES = {
    "English": "Samantha",
    "Spanish": "Monica",
    "French": "Amelie",
    "German": "Anna",
    "Italian": "Alice",
    "Chinese": "Ting-Ting",
    "Russian": "Milena",
    "Japanese": "Kyoko",
    "Korean": "Yuna",
}


# ----------------------------- Load Whisper -----------------------------

print("\nLoading local Whisper model...")

model = WhisperModel(
    "base.en",
    device="cpu",
    compute_type="int8"
)

print("Whisper model loaded.")


# ----------------------------- Record -----------------------------

def record_audio():

    print("\n----------------------------")
    print("VOICE TRANSLATOR - RECORDING")
    print("----------------------------")

    input("\nPress Enter to START recording...")

    print("Recording...")
    print("Press Enter again to STOP recording.")

    audio_data = []
    recording = True

    def callback(indata, frames, time, status):

        if status:
            print("Audio status:", status)

        if recording:
            audio_data.append(indata.copy())

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        callback=callback
    )

    stream.start()

    input()

    recording = False

    stream.stop()
    stream.close()

    if not audio_data:

        print("No audio was recorded.")

        return None

    audio = np.concatenate(audio_data, axis=0)

    return audio


# ----------------------------- Save Recordings -----------------------------

def save_recording(audio):

    filename = SAVE_FOLDER / (
        datetime.now().strftime(
            "recording_%Y%m%d_%H%M%S.wav"
        )
    )

    sf.write(
        filename,
        audio,
        SAMPLE_RATE
    )

    print(f"\nSaved as: {filename}")

    delete_old_recordings()

    return filename


# ----------------------------- Delete Old Recordings -----------------------------

def delete_old_recordings():

    files = sorted(
        SAVE_FOLDER.glob("recording_*.wav"),
        key=lambda f: f.stat().st_mtime
    )

    while len(files) > MAX_FILES:

        oldest = files.pop(0)

        print(
            f"Deleting old recording: {oldest.name}"
        )

        oldest.unlink()


# ----------------------------- Transcribe Audio -----------------------------

def transcribe_audio(filename):

    print("\nAI is listening to your recording...")
    print("Transcribing locally...")

    segments, info = model.transcribe(
        str(filename),
        beam_size=5
    )

    text = " ".join(
        segment.text.strip()
        for segment in segments
    )

    print("\n-----------------------------")
    print("Original transcription:")
    print(text)
    print("-----------------------------")

    return text


# ----------------------------- Install Translation Model -----------------------------

def install_translation_model(target_language):

    target_code = LANGUAGE_CODES[target_language]

    # No translation is needed for English.
    if target_code == "en":
        return

    print(
        f"\nChecking English → {target_language} translation model..."
    )

    installed_languages = (
        argostranslate.translate.get_installed_languages()
    )

    english = next(
        (
            language
            for language in installed_languages
            if language.code == "en"
        ),
        None
    )

    target = next(
        (
            language
            for language in installed_languages
            if language.code == target_code
        ),
        None
    )

    # Check whether the translation pair already exists.
    if english and target:

        try:
            english.get_translation(target)

            print("Translation model is already installed.")

            return

        except Exception:
            pass

    print(
        "Translation model not installed."
    )

    print(
        f"Downloading English → {target_language} model..."
    )

    argostranslate.package.update_package_index()

    packages = (
        argostranslate.package.get_available_packages()
    )

    package = next(
        (
            package
            for package in packages
            if package.from_code == "en"
            and package.to_code == target_code
        ),
        None
    )

    if package is None:

        raise RuntimeError(
            f"No Argos translation model found for "
            f"English → {target_language}."
        )

    download_path = package.download()

    argostranslate.package.install_from_path(
        download_path
    )

    print(
        f"English → {target_language} model installed."
    )


# ----------------------------- Translate Text -----------------------------

def translate_text(text, target_language):

    print(f"\nTranslating to {target_language}...")

    language_codes = {
        "English": "en",
        "Japanese": "ja",
    }

    target_code = language_codes.get(target_language)

    if target_code is None:
        raise ValueError(
            f"Unsupported target language: {target_language}"
        )

    # English -> English
    if target_code == "en":
        translated_text = text

    else:

        data = urllib.parse.urlencode({
            "q": text,
            "source": "en",
            "target": target_code,
            "format": "text"
        }).encode("utf-8")

        request = urllib.request.Request(
            "http://127.0.0.1:5000/translate",
            data=data,
            method="POST"
        )

        try:

            with urllib.request.urlopen(
                request,
                timeout=30
            ) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

            translated_text = result["translatedText"]

        except Exception as error:

            raise RuntimeError(
                "Could not connect to the local translation server. "
                "Make sure it is running on http://127.0.0.1:5000"
            ) from error

    print("\n-----------------------------")
    print("Translation:")
    print(translated_text)
    print("-----------------------------")

    return translated_text
# ----------------------------- Generate Voice -----------------------------

def generate_ai_voice(text, language):

    print(f"\nGenerating voice in {language}...")

    output_file = SAVE_FOLDER / (
        datetime.now().strftime(
            f"translated_{language}_%Y%m%d_%H%M%S.aiff"
        )
    )

    voice = VOICE_NAMES.get(
        language,
        "Samantha"
    )

    print(f"Using macOS voice: {voice}")

    subprocess.run(
        [
            "say",
            "-v",
            voice,
            "-o",
            str(output_file),
            text
        ],
        check=True
    )

    print(f"\nVoice saved as: {output_file}")

    return output_file
# ----------------------------- Play Recording -----------------------------

def play_recording(audio):

    print("\nPlaying recording...")

    sd.play(
        audio,
        SAMPLE_RATE
    )

    sd.wait()

    print("Finished!")


# ----------------------------- Play Translated Audio -----------------------------

def play_translated_audio(filename):

    print(
        "\nPlaying translated audio..."
    )

    print(
        f"File: {filename}"
    )

    subprocess.run(
        [
            "afplay",
            str(filename)
        ],
        check=True
    )

    print("Finished!")


# ----------------------------- Choose Language -----------------------------

def choose_language():

    print("\n-----------------------------")
    print("Please choose a translation language.")
    print("-----------------------------")

    for number, language in LANGUAGES.items():

        print(
            f"{number}. {language}"
        )

    while True:

        choice = input(
            "\nChoose a language: "
        ).strip()

        if choice in LANGUAGES:

            return LANGUAGES[choice]

        print(
            "Invalid choice. "
            "Please enter a number corresponding "
            "to the language."
        )


# ----------------------------- Main Program -----------------------------

while True:

    target_language = choose_language()

    audio = record_audio()

    if audio is None:
        continue

    original_file = save_recording(
        audio
    )

    play_recording(
        audio
    )

    original_text = transcribe_audio(
        original_file
    )

    translated_text = translate_text(
        original_text,
        target_language
    )

    translated_audio_file = generate_ai_voice(
        translated_text,
        target_language
    )

    play_translated_audio(
        translated_audio_file
    )

    print("\n-----------------------------")
    print("Finished!")
    print("-----------------------------")

    again = input(
        "\nRecord another? (y/n): "
    ).strip().lower()

    if again != "y":

        print(
            "\nGoodbye!"
        )

        break