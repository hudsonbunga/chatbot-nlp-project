# Customer Support Intent Classifier: Director's Script

*This script is designed for you to record your screen FIRST, and then record your voice over it later. Follow the "ACTION" steps to shoot your video, and read the "VOICEOVER" steps into your microphone.*

---

## Scene 1: Introduction (0:00 - 0:15)

**ACTION (What to do on screen):**
1. Open your browser and go to your GitHub repository (https://github.com/hudsonbunga/chatbot-nlp-project).
2. Scroll down slightly so the Architecture Diagram in your README.md is clearly visible on the screen.
3. Move your mouse slightly over the diagram to show you are presenting it.

**VOICEOVER (What to say):**
> "Hello everyone! I'm Hudson, a Data Science student, and I'm incredibly excited to present the project I developed during my internship at Pinnacle Labs. 
> 
> My project is a Customer Support Intent Classifier. But rather than just building a basic python script, I decided to engineer a full, production-ready MLOps pipeline."

---

## Scene 2: The Data & Problem (0:15 - 0:45)

**ACTION (What to do on screen):**
1. Open VS Code (or your code editor).
2. Open the notebooks/01_exploratory_data_analysis.ipynb file.
3. Scroll down slowly to show the graphs and data analysis you did.
4. Switch to open src/models/train_model.py and highlight the XGBoost and TF-IDF code sections with your mouse.

**VOICEOVER (What to say):**
> "The goal of this project was to automate customer support triage. During the Exploratory Data Analysis phase, I discovered a massive real-world problem: severe class imbalance. Basic queries like 'password reset' dominated 80% of the traffic, while critical issues like 'refund requests' were rare. 
>
> To solve this, I built a custom preprocessing pipeline using TF-IDF feature extraction. Instead of deleting data, I used algorithmic Inverse Proportional Sample Weighting to force my XGBoost Classifier to penalize misclassifications on rare intents heavily. After rigorous hyperparameter tuning, the model stabilized at an 87% Macro F1-score."

---

## Scene 3: The Live Demo (0:45 - 1:45)

**ACTION (What to do on screen):**
1. Open your PowerShell Terminal at the bottom of VS Code.
2. Type 'docker compose up -d' and hit Enter. Let the screen show the container starting up.
3. Once started, type 'python chatbot_cli.py' and hit Enter to launch your interactive chat script.
4. Type exactly: 'I forgot my password, how do I reset it?' and hit Enter. Wait for the [PASSWORD_RESET] response.
5. Next, type exactly: 'Where is my tracking number?' and hit Enter. Wait for the [SHIPPING_INQUIRY] response.

**VOICEOVER (What to say):**
> "But a model is useless if it's stuck on a laptop. I deployed the XGBoost model by wrapping it in an asynchronous FastAPI server and containerizing it with Docker. Let's see it live!
> 
> By running my terminal client, which connects directly to the Docker container, I can type a standard support question. As you can see, the API instantly classifies it as a 'password reset' or a 'shipping inquiry' intent in under 20 milliseconds."

---

## Scene 4: The Safety Guardrail (1:45 - 2:15)

**ACTION (What to do on screen):**
1. Still in the chatbot_cli.py terminal, type a completely random question: 'What is the weather in New York today?' and hit Enter.
2. Highlight the response with your mouse: '[HUMAN_AGENT] (Confidence: 18.2%)'.
3. Type 'quit' to exit the script.

**VOICEOVER (What to say):**
> "But here is the most important feature: the business safety guardrail. If I ask it an out-of-domain question about the weather, the model's confidence drops. 
> 
> Because I programmed a strict 60% fallback threshold, the API refuses to guess and safely overrides the intent to route to a HUMAN_AGENT queue. This protects the company from automated AI hallucinations and ensures customers get the right help."

---

## Scene 5: Conclusion (2:15 - 2:30)

**ACTION (What to do on screen):**
1. Switch your browser back to your LinkedIn Profile or the Pinnacle Labs LinkedIn page.

**VOICEOVER (What to say):**
> "Throughout this project, I learned that training a model is only 10% of the battle. This internship strengthened my understanding of CI/CD pipelines, Docker, statistical monitoring, and building AI that is safe for production. 
> 
> A massive thank you to my mentors at Pinnacle Labs for bridging the gap between Data Science and Software Engineering for me. Thank you for watching, and feel free to connect with me here on LinkedIn. Have a great day!"
