import os
import json
import traceback
from flask import Flask, request, jsonify, send_from_directory
from google import genai

app = Flask(__name__, static_folder='frontend', static_url_path='')

# Securely fetch API key from environment variable (NOT hardcoded)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

try:
    if GEMINI_API_KEY:
        client = genai.Client(api_key=GEMINI_API_KEY)
    else:
        client = None
        print("WARNING: GEMINI_API_KEY environment variable not set.")
except Exception as e:
    print(f"Error initializing Gemini Client: {e}")
    client = None

@app.route('/')
def serve_frontend():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    if os.path.exists(os.path.join(app.static_folder, path)):
        return send_from_directory(app.static_folder, path)
    return "File not found", 404

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON payload provided"}), 400
        
    headline = data.get('headline', '')
    print(f"Analyzing headline: {headline}")
    
    prompt = f"""You are an advanced political bias analysis system.
IMPORTANT:
* Evaluate the political leaning of the following headline.
* Make your own independent judgment.
* If it uses negative framing against activists/liberals or promotes conservative values, it is Right.
* If it praises activists or focuses on systemic issues/climate crisis positively, it is Left.
* If it is purely objective and factual (e.g. "Thousands protest..."), it is Center.
* Return ONLY strict JSON.
* Ensure confidence is an integer between 0 and 100.

Headline:
"{headline}"

Output format:
{{
"final_bias": "",
"confidence": 0,
"sentiment": "",
"biased_words": [],
"reasoning": ""
}}"""

    try:
        if not client:
            raise Exception("Gemini client not initialized. Is GEMINI_API_KEY set?")
            
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
        )
        
        text_resp = response.text.strip()
        if text_resp.startswith("```json"): text_resp = text_resp[7:]
        if text_resp.startswith("```"): text_resp = text_resp[3:]
        if text_resp.endswith("```"): text_resp = text_resp[:-3]
        
        parsed = json.loads(text_resp.strip())
        
        # Format to neural network branding
        reasoning = parsed.get("reasoning", "")
        reasoning = reasoning.replace("I ", "The neural network ").replace("my ", "its ")
        parsed["reasoning"] = reasoning
        
        bias_str = parsed.get("final_bias", "").lower()
        conf = parsed.get("confidence", 50)
        
        # Handle cases where API returns 0.95 instead of 95
        try:
            conf = float(conf)
            if conf <= 1.0 and conf > 0:
                conf = conf * 100
            conf = round(conf)
        except ValueError:
            conf = 50
            
        parsed["confidence"] = conf
        
        score = 50
        if "left" in bias_str: score = 50 - (conf / 2)
        elif "right" in bias_str: score = 50 + (conf / 2)
        parsed["meter_score"] = score

        return jsonify(parsed)
        
    except Exception as e:
        print(f"Server Error: {traceback.format_exc()}")
        return jsonify({
            "final_bias": "Center",
            "confidence": 50,
            "sentiment": "Error",
            "biased_words": [],
            "reasoning": f"Neural Network Error: {str(e)}",
            "meter_score": 50
        }), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8000))
    app.run(host='0.0.0.0', port=port, debug=False)
