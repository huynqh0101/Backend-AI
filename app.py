"""Flask API server cho trợ lý Đông y (GraphRAG + LangGraph)."""

import logging
import os

from flask import Flask, jsonify, request
from flask_cors import CORS

from GraphRAG.langgraph_agent import ask_dongyi

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "ok"}), 200


@app.route("/generate", methods=["POST"])
def generate_response():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid or missing JSON body"}), 400

    user_question = data.get("question")
    if not isinstance(user_question, str) or not user_question.strip():
        return jsonify({"error": "Missing or empty 'question' in request body"}), 400

    custom_prompt = data.get("prompt")
    if custom_prompt is not None and not isinstance(custom_prompt, str):
        return jsonify({"error": "'prompt' must be a string"}), 400

    thread_id = data.get("thread_id")
    if thread_id is not None and not isinstance(thread_id, str):
        return jsonify({"error": "'thread_id' must be a string"}), 400

    try:
        result = ask_dongyi(
            question=user_question.strip(),
            thread_id=thread_id,
            custom_prompt=custom_prompt,
        )
        return jsonify(
            {
                "answer": result["answer"],
                "sources": result["sources"],
                "thread_id": result["thread_id"],
                "used_fallback": result["used_fallback"],
                "cypher": result["cypher"],
            }
        ), 200
    except Exception:
        logger.exception("Unhandled error while processing /generate")
        return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5001"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
