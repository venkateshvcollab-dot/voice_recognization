# translator.py
import whisper
import sounddevice as sd
import numpy as np
import torch
import sys
import os
from datetime import datetime

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
SAMPLE_RATE = 16000  # Whisper native audio frequency
MODEL_SIZE = "small" # 'small' gives accurate foreign language detection and translation
OUTPUT_FILE = "transcription_output.txt"


def load_whisper_model():
    """Loads the model onto GPU if available, otherwise CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[1/3] 🔄 Loading Whisper model '{MODEL_SIZE}' on {device.upper()}...")
    print("      (If running for the first time, it will download ~460MB automatically)")
    model = whisper.load_model(MODEL_SIZE, device=device)
    print("      ✅ Model ready!")
    return model


def normalize_audio(audio_data):
    """Normalizes mic volume so Whisper clearly catches foreign accents and vowels."""
    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        return audio_data / max_val * 0.95
    return audio_data


def record_voice(duration_seconds=5):
    """Captures audio directly from the default microphone."""
    print(f"\n[2/3] 🎤 RECORDING for {duration_seconds} seconds...")
    print("      👉 Speak now in ANY language...")

    audio = sd.rec(
        int(duration_seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()

    print("      ⏹️ Recording finished!")
    return audio.flatten()


def save_to_text_file(detected_lang, original_text, translated_text, filename=OUTPUT_FILE):
    """Appends the transcription & translation results to a UTF-8 text file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    file_content = f"""
================================================================================
RECORDING ENTRY: {timestamp}
================================================================================
Detected Language : {detected_lang.upper()}
Original Speech   : {original_text if original_text else '[No speech detected]'}
Translated (EN)   : {translated_text if translated_text else '[No speech detected]'}
================================================================================
"""
    with open(filename, "a", encoding="utf-8") as file:
        file.write(file_content)
    
    absolute_path = os.path.abspath(filename)
    print(f"💾 Saved to text file: {absolute_path}")


def process_speech(model, audio_data):
    """
    1. Normalizes audio.
    2. Identifies the spoken language.
    3. Accurately transcribes original text using beam search.
    4. Accurately translates text into English using beam search.
    5. Saves result to text file.
    """
    print("\n[3/3] ⚙️ Processing speech with high accuracy...")
    use_fp16 = torch.cuda.is_available()

    # Step A: Normalize audio volume
    audio_data = normalize_audio(audio_data)

    # Step B: Identify language with log-Mel spectrogram
    audio_padded = whisper.pad_or_trim(audio_data)
    mel = whisper.log_mel_spectrogram(audio_padded).to(model.device)
    _, probs = model.detect_language(mel)
    detected_lang = max(probs, key=probs.get)
    confidence = probs[detected_lang]

    # Step C: Transcribe in original language (locked to detected language + beam search)
    transcription_result = model.transcribe(
        audio_data,
        language=detected_lang,
        task="transcribe",
        beam_size=5,
        best_of=5,
        temperature=0.0,
        condition_on_previous_text=False,
        fp16=use_fp16
    )
    original_text = transcription_result["text"].strip()

    # Step D: Translate to English (locked to detected language + beam search)
    translation_result = model.transcribe(
        audio_data,
        language=detected_lang,
        task="translate",
        beam_size=5,
        best_of=5,
        temperature=0.0,
        condition_on_previous_text=False,
        fp16=use_fp16
    )
    translated_text = translation_result["text"].strip()

    # Step E: Display results in terminal
    print("\n" + "=" * 60)
    print(f"🌐 DETECTED LANGUAGE : {detected_lang.upper()} ({confidence*100:.1f}% confidence)")
    print("-" * 60)
    print(f"📝 ORIGINAL SPEECH   : {original_text if original_text else '[No speech detected]'}")
    print(f"🔤 TRANSLATED (EN)   : {translated_text if translated_text else '[No speech detected]'}")
    print("=" * 60)

    # Step F: Save to file
    save_to_text_file(detected_lang, original_text, translated_text)


def view_text_file(filename=OUTPUT_FILE):
    """Displays the saved file contents in the console."""
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                print(f"\n--- CONTENT OF {filename} ---")
                print(content)
            else:
                print(f"\n⚠️ '{filename}' is currently empty.")
    else:
        print(f"\n⚠️ No text file created yet. Record some speech first!")


def main():
    model = load_whisper_model()

    while True:
        print("\n" + "═" * 45)
        print("         🎙️  WHISPER STT & TRANSLATOR")
        print("═" * 45)
        print("1. Speak and Translate (5 seconds)")
        print("2. Speak and Translate (Custom duration)")
        print("3. View Output Text File Content")
        print("4. Exit")
        print("═" * 45)
        
        choice = input("Select an option (1-4): ").strip()

        if choice == "1":
            audio = record_voice(duration_seconds=5)
            process_speech(model, audio)

        elif choice == "2":
            try:
                sec = int(input("Enter duration in seconds (e.g., 8, 10, 15): "))
                if sec <= 0:
                    print("❌ Please enter a positive number of seconds.")
                    continue
                audio = record_voice(duration_seconds=sec)
                process_speech(model, audio)
            except ValueError:
                print("❌ Invalid number entered.")

        elif choice == "3":
            view_text_file()

        elif choice == "4":
            print("\n👋 Goodbye!")
            sys.exit(0)

        else:
            print("❌ Invalid selection. Please choose 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()