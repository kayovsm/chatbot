import os
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
from openai import OpenAI
from gtts import gTTS
import pygame
from dotenv import load_dotenv
import time

# Carrega variaveis de ambiente
load_dotenv(override=True)

# Inicializa cliente OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Inicializa mixer para audio
pygame.mixer.init()

def print_debug(tag, message):
    """Padrao de log do projeto APPROVES"""
    print(f"[{tag}] {message}")

def record_audio(filename="input.wav", duration=5, fs=44100):
    """Captura audio do microfone"""
    print_debug("RECORDER", f"Gravando por {duration} segundos")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()
    print_debug("RECORDER", "Gravacao finalizada")
    write(filename, fs, recording)

def transcribe_whisper(filename="input.wav"):
    """Transcricao usando Whisper da OpenAI"""
    print_debug("WHISPER", "Transcrevendo audio com Whisper")
    with open(filename, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="text"
        )
    return transcript

def chat_with_gpt(prompt_text):
    """Processamento via ChatGPT"""
    print_debug("CHATGPT", f"Processando: {prompt_text}")
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {
                "role": "system",
                "content": "Você é um assistente útil e amigável. Responda de forma curta e no idioma do usuário."
            },
            {"role": "user", "content": prompt_text}
        ]
    )
    return response.choices[0].message.content

def speak_gtts(text, lang='pt-br', filename="response.mp3"):
    """Sintese de voz via gTTS"""
    print_debug("GTTS", f"Gerando audio: {text}")
    tts = gTTS(text=text, lang=lang)
    tts.save(filename)
    
    pygame.mixer.music.load(filename)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

def main():
    """Fluxo principal do chatbot"""
    if not os.getenv("OPENAI_API_KEY"):
        print_debug("ERROR", "OPENAI_API_KEY nao encontrada no .env")
        return

    print_debug("SYSTEM", "Iniciando Chatbot de Voz (Whisper + ChatGPT + gTTS)")
    try:
        while True:
            record_audio()
            user_text = transcribe_whisper()
            
            if not user_text.strip():
                print_debug("SYSTEM", "Nenhum audio detectado")
                continue
            
            print(f"> Você disse: {user_text}")

            if any(word in user_text.lower() for word in ["sair", "encerrar", "parar"]):
                print_debug("SYSTEM", "Encerrando processo")
                break

            gpt_response = chat_with_gpt(user_text)
            speak_gtts(gpt_response)
            time.sleep(1)

    except KeyboardInterrupt:
        print_debug("SYSTEM", "Interrompido pelo usuario")
    except Exception as e:
        print_debug("ERROR", f"Falha inesperada: {e}")

if __name__ == "__main__":
    main()