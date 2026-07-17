import requests
import json
import time

API_URL = "http://localhost:8000/predict"

def main():
    print("========================================")
    print("🤖 Customer Support Chatbot Client 🤖")
    print("========================================")
    print("Type 'quit' to exit.\n")
    
    while True:
        # 1. Get user input
        user_input = input("You: ")
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
            
        if not user_input.strip():
            continue
            
        # 2. Prepare the payload for the API
        payload = {"text": user_input}
        
        try:
            # 3. Send the HTTP POST request to your FastAPI backend
            response = requests.post(API_URL, json=payload, timeout=5)
            response.raise_for_status() # Check for HTTP errors
            
            # 4. Parse the AI's response
            data = response.json()
            intent = data.get("intent")
            confidence = data.get("confidence")
            
            print(f"🤖 Chatbot: Looks like you need help with: [{intent.upper()}] (Confidence: {confidence:.1%})\n")
            
        except requests.exceptions.ConnectionError:
            print("❌ Error: Cannot connect to the API. Is your Docker container running?\n")
        except Exception as e:
            print(f"❌ Error: {e}\n")

if __name__ == "__main__":
    main()
