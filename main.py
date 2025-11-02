from flask import Flask, request, jsonify
from main import run_orchestrator, init_state

app = Flask(__name__)
state = init_state()

@app.route("/")
def home():
    return {"status": "MiniDxO backend running"}

@app.route("/message", methods=["POST"])
def message():
    data = request.get_json()
    user_input = data.get("message", "")
    result = run_orchestrator(state, user_input)
    return jsonify(result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
