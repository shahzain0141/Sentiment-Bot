# app.py
import os
import streamlit as st
import speech_recognition as sr
import sounddevice as sd
import requests
import sqlite3
import base64
import time
import pandas as pd  # ← ADD THIS IMPORT
from cryptography.fernet import Fernet
from openai import OpenAI

# ----------------------------
# Environment Setup
# ----------------------------
from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("⚠️ OPENAI_API_KEY not found in .env file")
client = OpenAI(api_key=OPENAI_API_KEY)

# ----------------------------
# Encryption Setup
# ----------------------------
KEY_FILE = "secret.key"

if not os.path.exists(KEY_FILE):
    key = Fernet.generate_key()
    with open(KEY_FILE, "wb") as key_file:
        key_file.write(key)
else:
    with open(KEY_FILE, "rb") as key_file:
        key = key_file.read()

cipher = Fernet(key)

def encrypt_text(text):
    return cipher.encrypt(text.encode())

def decrypt_text(token):
    return cipher.decrypt(token).decode()

# ----------------------------
# Database Setup (local encrypted history)
# ----------------------------
conn = sqlite3.connect("chat_history.db")
c = conn.cursor()
c.execute("""CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                emotion TEXT,
                text BLOB,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )""")
conn.commit()

def save_history(emotion, text):
    # Check if this exact text was already saved recently (within last minute)
    c.execute("""SELECT COUNT(*) FROM history 
                 WHERE text = ? AND datetime(timestamp) > datetime('now', '-1 minute')""", 
              (encrypt_text(text),))
    
    if c.fetchone()[0] == 0:  # Only save if not duplicate
        enc_text = encrypt_text(text)
        c.execute("INSERT INTO history (emotion, text) VALUES (?, ?)", (emotion, enc_text))
        conn.commit()
        return True
    return False

def get_history():
    c.execute("SELECT emotion, text, timestamp FROM history ORDER BY timestamp DESC LIMIT 10")
    rows = c.fetchall()
    return [(e, decrypt_text(t), ts) for e, t, ts in rows]

# ----------------------------
# Emotion Detection with OpenAI (WITHOUT auto-saving)
# ----------------------------
def detect_emotion_only(user_input):
    """Detects emotion without saving to history"""
    prompt = f"""Analyze the emotion in this text: '{user_input}'
    
    Respond with ONLY ONE WORD from these options:
    - Negative (if expressing sadness, anger, fear, anxiety, depression, stress, pain, frustration, etc.)
    - Positive (if expressing happiness, joy, excitement, gratitude, love, satisfaction, etc.)  
    - Neutral (if neutral, factual, or unclear emotional tone)
    
    Examples:
    - "I am not feeling good" → Negative
    - "I feel sad today" → Negative
    - "I'm so happy!" → Positive
    - "What time is it?" → Neutral"""
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": "You are an emotion detection assistant. Respond with only one word: Positive, Negative, or Neutral."},
                  {"role": "user", "content": prompt}],
        temperature=0  # Make it more consistent
    )
    return response.choices[0].message.content.strip()

def detect_emotion_and_save(user_input):
    """Detects emotion AND saves to history (use this for new user input only)"""
    emotion = detect_emotion_only(user_input)
    save_history(emotion, user_input)
    return emotion

# ----------------------------
# Motivational Response Generator
# ----------------------------
def generate_motivational_reply(emotion):
    prompt = f"The user feels {emotion}. Provide a short motivational and empathetic response."
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": "You are a kind and empathetic assistant."},
                  {"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()

# ----------------------------
# Speech-to-Text (Realtime)
# ----------------------------
import sounddevice as sd
import soundfile as sf
import numpy as np

def speech_to_text():
    st.info("🎤 Speak now... (recording for 5 seconds)")
    duration = 5  # seconds
    samplerate = 16000  # Whisper prefers 16kHz

    try:
        # Record from mic
        recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16')
        sd.wait()  # Wait until recording is finished

        # Save to WAV
        sf.write("temp.wav", recording, samplerate)

        # Send to OpenAI Whisper
        with open("temp.wav", "rb") as f:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                language="en"  # 👈 Force English output
            )

        return transcript.text

    except Exception as e:
        st.error(f"Sounddevice error: {e}")
        return ""

# ----------------------------
# Nearby Psychiatrists via Geoapify
# ----------------------------
def find_nearby_psychiatrists(location="Rawalpindi"):
    """
    Uses Geoapify Places API to find nearby hospitals, clinics, doctors, or psychiatrists.
    """
    api_key = os.getenv("GEOAPIFY_API_KEY")
    if not api_key:
        return [{"error": "Geoapify API key missing. Add GEOAPIFY_API_KEY to your .env"}]

    try:
        # Step 1: Geocode city name to lat/lon
        geocode_url = f"https://api.geoapify.com/v1/geocode/search?text={location}&apiKey={api_key}"
        geo_resp = requests.get(geocode_url, timeout=15).json()
        if not geo_resp.get("features"):
            return [{"error": "Location not found"}]

        lat = geo_resp["features"][0]["properties"]["lat"]
        lon = geo_resp["features"][0]["properties"]["lon"]
        
        # Override with Rawalpindi coordinates if needed
        if location.lower() == "rawalpindi":
            lat, lon = 33.6844, 73.0479

        # Step 2: Search for healthcare places nearby
        categories = [
            "healthcare.hospital",
            "healthcare.clinic", 
            "healthcare.doctor",
            "healthcare.psychiatrist"
        ]
        
        all_results = []
        
        for cat in categories:
            places_url = (
                f"https://api.geoapify.com/v2/places?"
                f"categories={cat}&filter=circle:{lon},{lat},10000&limit=10&apiKey={api_key}"
            )
            
            places_resp = requests.get(places_url, timeout=15)
            if places_resp.status_code == 200:
                data = places_resp.json()
                
                if "features" in data and len(data["features"]) > 0:
                    for place in data["features"]:
                        props = place["properties"]
                        name = props.get("name", "Unnamed")
                        addr = props.get("formatted", "No address")
                        
                        # Add to results
                        all_results.append({
                            "name": name,
                            "address": addr,
                            "lat": props.get("lat"),
                            "lon": props.get("lon"),
                            "category": cat,
                            "categories": props.get("categories", [])
                        })

        if not all_results:
            return [{"error": "No healthcare providers found nearby"}]

        # Remove duplicates based on name and address
        unique_results = []
        seen = set()
        for result in all_results:
            key = (result["name"], result["address"])
            if key not in seen:
                seen.add(key)
                unique_results.append(result)

        return unique_results

    except requests.exceptions.RequestException as e:
        return [{"error": f"API request failed: {str(e)}"}]
    except Exception as e:
        return [{"error": f"Unexpected error: {str(e)}"}]

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Silent Friend", page_icon="🤖", layout="centered")

st.title("🤖 Silent Friend – AI-Powered Emotional Support Chatbot")
st.caption("Your private space to reflect silently. Responses only when you ask.")

# Initialize session state to track current input and emotion
if 'current_input' not in st.session_state:
    st.session_state.current_input = ""
if 'current_emotion' not in st.session_state:
    st.session_state.current_emotion = ""

# Input options
st.subheader("💬 Enter your thoughts")
user_input = st.text_area("Type here:", "")

# Handle speech input
if st.button("🎤 Speak instead"):
    spoken_text = speech_to_text()
    if spoken_text:
        st.write("You said:", spoken_text)
        user_input = spoken_text
        # Force update session state and process immediately
        st.session_state.current_input = user_input
        st.session_state.current_emotion = detect_emotion_and_save(user_input)
        st.rerun()  # Refresh the page to show results

# Process new input (detect emotion and save to history)
if user_input and user_input != st.session_state.current_input:
    st.session_state.current_input = user_input
    st.session_state.current_emotion = detect_emotion_and_save(user_input)

# Show current emotion if we have input
if st.session_state.current_input:
    if not st.session_state.current_emotion:
        st.session_state.current_emotion = detect_emotion_only(st.session_state.current_input)
    
    st.success(f"Detected Emotion: **{st.session_state.current_emotion}**")

    # Show motivational reply only if requested
    if st.button("💡 Need Motivation?"):
        reply = generate_motivational_reply(st.session_state.current_emotion)
        st.info(reply)

# ----------------------------
# FIXED MAP SECTION - REPLACE YOUR OLD ONE WITH THIS
# ----------------------------
st.subheader("🗺️ Find Nearby Mental Health Professionals")
user_location = st.text_input("Enter your city or area:", "Rawalpindi")

if st.button("Search Psychiatrists"):
    with st.spinner("Searching for mental health professionals..."):
        results = find_nearby_psychiatrists(user_location)
    
    if results and "error" in results[0]:
        st.error(results[0]["error"])
    elif results:
        # Collect valid map points
        valid_map_points = []
        
        st.success(f"Found {len(results)} healthcare facilities")
        
        for idx, place in enumerate(results, start=1):
            st.markdown(f"**{idx}. {place['name']}**")
            st.write(f"📍 {place['address']}")
            
            # Check if coordinates are valid
            lat = place.get('lat')
            lon = place.get('lon')
            
            if lat is not None and lon is not None:
                try:
                    lat_float = float(lat)
                    lon_float = float(lon)
                    
                    # Validate coordinate ranges
                    if -90 <= lat_float <= 90 and -180 <= lon_float <= 180:
                        valid_map_points.append({
                            "lat": lat_float, 
                            "lon": lon_float,
                            "name": place['name']
                        })
                        st.write(f"🌍 Coordinates: {lat_float:.4f}, {lon_float:.4f}")
                    else:
                        st.write("⚠️ Invalid coordinates received")
                except (ValueError, TypeError):
                    st.write("⚠️ Invalid coordinate format")
            else:
                st.write("⚠️ No coordinates available")
            
            st.write("---")
        
        # Display map with all valid points
        if valid_map_points:
            st.subheader("📍 Locations on Map")
            try:
                # Create a DataFrame for better map display
                df = pd.DataFrame(valid_map_points)
                st.map(df)
                st.success(f"Showing {len(valid_map_points)} locations on map")
            except Exception as e:
                st.error(f"Map display error: {e}")
                # Fallback: show individual maps
                st.warning("Showing individual maps instead:")
                for point in valid_map_points:
                    st.write(f"📍 **{point['name']}**")
                    try:
                        st.map([{"lat": point["lat"], "lon": point["lon"]}])
                    except Exception as inner_e:
                        st.error(f"Failed to show map for {point['name']}: {inner_e}")
        else:
            st.warning("❌ No valid coordinates found for mapping. This could be due to:")
            st.info("• API returning incomplete data\n• Network connectivity issues\n• Location not found in database")
    else:
        st.warning("No results found")

# Show History
st.subheader("📜 Recent Emotional Reflections (Private & Encrypted)")
history = get_history()
for e, t, ts in history:
    st.write(f"[{ts}] {t} → **{e}**")
    