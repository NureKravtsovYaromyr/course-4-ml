import os
from pathlib import Path
import wave

BASE_DIR = Path(__file__).resolve().parent
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(BASE_DIR / "credentials.json")

from pydub import AudioSegment
from google.cloud import speech
from google.cloud import storage

# ======= НАЛАШТУВАННЯ =======
filepath = BASE_DIR / "audio_wav"
output_filepath = BASE_DIR / "transcripts"
bucketname = "uni_k_y"
# ============================

def mp3_to_wav(audio_file_name):
    audio_file_name = Path(audio_file_name)
    if audio_file_name.suffix.lower() == ".mp3":
        sound = AudioSegment.from_mp3(audio_file_name)
        audio_file_name = audio_file_name.with_suffix(".wav")
        sound.export(audio_file_name, format="wav")
    return audio_file_name

def stereo_to_mono(audio_file_name):
    sound = AudioSegment.from_wav(audio_file_name)
    sound = sound.set_channels(1)
    sound.export(audio_file_name, format="wav")

def frame_rate_channel(audio_file_name):
    with wave.open(str(audio_file_name), "rb") as wave_file:
        frame_rate = wave_file.getframerate()
        channels = wave_file.getnchannels()
        return frame_rate, channels

def upload_blob(bucket_name, source_file_name, destination_blob_name):
    storage_client = storage.Client()
    bucket = storage_client.get_bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)
    blob.upload_from_filename(source_file_name)
    print(f"Файл {source_file_name} завантажено до {bucket_name}.")

def delete_blob(bucket_name, blob_name):
    storage_client = storage.Client()
    bucket = storage_client.get_bucket(bucket_name)
    blob = bucket.blob(blob_name)
    blob.delete()
    print(f"Файл {blob_name} видалено з {bucket_name}.")

def google_transcribe(audio_file_name):
    file_name = filepath / audio_file_name

    file_name = mp3_to_wav(file_name)
    frame_rate, channels = frame_rate_channel(file_name)

    if channels > 1:
        stereo_to_mono(file_name)

    destination_blob_name = Path(audio_file_name).stem + '.wav'
    upload_blob(bucketname, file_name, destination_blob_name)

    gcs_uri = 'gs://' + bucketname + '/' + destination_blob_name
    transcript = ''

    client = speech.SpeechClient()
    audio = speech.RecognitionAudio(uri=gcs_uri)
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=frame_rate,
        language_code='en-US'
    )

    operation = client.long_running_recognize(config=config, audio=audio)
    response = operation.result(timeout=10000)

    for result in response.results:
        transcript += result.alternatives[0].transcript

    delete_blob(bucketname, destination_blob_name)

    return transcript

def write_transcripts(transcript_filename, transcript):
    with open(output_filepath / transcript_filename, "w+") as f:
        f.write(transcript)

if __name__ == "__main__":
    os.makedirs(output_filepath, exist_ok=True)
    
    for audio_file_name in os.listdir(filepath):
        if audio_file_name.endswith('.mp3') or audio_file_name.endswith('.wav'):
            print(f"Обробка: {audio_file_name}")
            transcript = google_transcribe(audio_file_name)
            transcript_filename = Path(audio_file_name).stem + '.txt'
            write_transcripts(transcript_filename, transcript)
            print(f"Готово! Стенограма збережена: {transcript_filename}")
            print("-" * 50)
            print(transcript)
