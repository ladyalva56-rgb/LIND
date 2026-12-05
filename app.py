
import os
import uuid
import logging
from io import BytesIO

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-6.2-astra")

client = OpenAI(api_key=API_KEY) if API_KEY else None

# Almacenamiento temporal para este prototipo.
# Si reinicias Flask, tendrás que volver a subir los documentos.
documents = {}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "ok": True,
        "api_configured": client is not None
    })


def check_api():
    if client is None:
        return jsonify({
            "error": "Falta configurar OPENAI_API_KEY en tu archivo .env."
        }), 500


def get_output_text(response):
    text = getattr(response, "output_text", None)

    if not text:
        raise ValueError("La inteligencia artificial no devolvió contenido.")

    return text.strip()


@app.route("/api/analyze", methods=["POST"])
def analyze_document():
    api_error = check_api()
    if api_error:
        return api_error

    if "file" not in request.files:
        return jsonify({"error": "No se recibió ningún documento."}), 400

    pdf = request.files["file"]

    if not pdf or not pdf.filename:
        return jsonify({"error": "Selecciona un documento PDF."}), 400

    filename = secure_filename(pdf.filename)

    if not filename.lower().endswith(".pdf"):
        return jsonify({"error": "Solo se permiten archivos PDF."}), 400

    pdf_bytes = pdf.read()

    if not pdf_bytes:
        return jsonify({"error": "El documento está vacío."}), 400

    if len(pdf_bytes) > 20 * 1024 * 1024:
        return jsonify({"error": "El PDF supera el límite de 20 MB."}), 413

    if not pdf_bytes.startswith(b"%PDF"):
        return jsonify({"error": "El archivo no parece ser un PDF válido."}), 400

    try:
        # Subir el documento a OpenAI
        uploaded_file = client.files.create(
            file=(filename, BytesIO(pdf_bytes), "application/pdf"),
            purpose="user_data"
        )

        document_id = str(uuid.uuid4())

        documents[document_id] = {
            "file_id": uploaded_file.id,
            "filename": filename
        }

        instructions = """
Eres LIND, un asistente educativo especializado en acompañar
a estudiantes preuniversitarios y universitarios.

Analiza el PDF proporcionado y crea una guía de estudio útil,
clara y didáctica.

Organiza tu respuesta con estos apartados:

1. ¿De qué trata el documento?
Explica el tema principal con palabras sencillas.

2. ¿Por dónde debo comenzar?
Identifica los conocimientos previos y el primer tema que
debería estudiar.

3. Temas ordenados por prioridad
Organiza los temas desde los fundamentos hasta los más complejos.

4. Ruta de aprendizaje
Propón una secuencia de pasos para estudiar el documento.

5. Conceptos importantes
Identifica definiciones, fórmulas, ideas o términos clave.

6. Temas que podrían resultar difíciles
Explica qué partes necesitan mayor atención y por qué.

7. Recomendaciones de estudio
Da consejos concretos para aprovechar el material.

8. Mini diagnóstico
Formula cinco preguntas para comprobar la comprensión.

IMPORTANTE:
- Basa el análisis en el PDF.
- No inventes temas que no aparezcan en el documento.
- Si algo no se puede identificar, dilo claramente.
- Explica de forma sencilla, amigable y motivadora.
- No des por hecho que el estudiante ya domina el tema.
"""

        response = client.responses.create(
            model=MODEL,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_file",
                            "file_id": uploaded_file.id
                        },
                        {
                            "type": "input_text",
                            "text": instructions
                        }
                    ]
                }
            ]
        )

        analysis = get_output_text(response)

        return jsonify({
            "success": True,
            "document_id": document_id,
            "filename": filename,
            "analysis": analysis
        })

    except Exception as error:
        logger.exception("Error al analizar el PDF")
        return jsonify({
            "error": f"No se pudo analizar el documento: {str(error)}"
        }), 500


@app.route("/api/tutor", methods=["POST"])
def tutor():
    api_error = check_api()
    if api_error:
        return api_error

    data = request.get_json(silent=True) or {}

    document_id = data.get("document_id")
    message = (data.get("message") or "").strip()
    history = data.get("history", [])

    if not document_id or document_id not in documents:
        return jsonify({
            "error": "No encuentro tu documento. Vuelve a subir el PDF."
        }), 404

    if not message:
        return jsonify({"error": "Escribe tu pregunta para Lind."}), 400

    if not isinstance(history, list):
        history = []

    document = documents[document_id]

    try:
        conversation = []

        # Conservar un historial breve de la conversación
        for item in history[-12:]:
            if not isinstance(item, dict):
                continue

            role = item.get("role")
            content = item.get("content")

            if role in ("user", "assistant") and isinstance(content, str):
                conversation.append(f"{role.upper()}: {content[:4000]}")

        history_text = "\n".join(conversation)

        tutor_instructions = f"""
Eres Lind Tutor, el tutor personal de la plataforma educativa LIND.

Tu misión es acompañar al estudiante para que comprenda los temas
de su documento PDF y no se rinda fácilmente.

Tu personalidad:
- Amable, paciente, cercano y motivador.
- Explicas como un buen profesor que quiere que su alumno aprenda.
- Utilizas palabras sencillas y ejemplos cotidianos.
- No haces sentir mal al estudiante por equivocarse.

Tus reglas:
1. Responde teniendo en cuenta el documento PDF.
2. Explica paso a paso cuando el tema sea difícil.
3. Divide los conceptos complicados en partes pequeñas.
4. Usa ejemplos prácticos.
5. Si el estudiante no entiende, intenta explicarlo de otra manera.
6. Haz preguntas cortas para comprobar si comprendió.
7. No entregues solamente respuestas: enseña el procedimiento.
8. Si la información no aparece en el documento, acláralo.
9. Motiva al estudiante sin exagerar ni infantilizarlo.
10. Responde en español, salvo que te pidan otro idioma.

Historial reciente:
{history_text}
"""

        response = client.responses.create(
            model=MODEL,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_file",
                            "file_id": document["file_id"]
                        },
                        {
                            "type": "input_text",
                            "text": (
                                tutor_instructions
                                + "\n\nPregunta actual del estudiante:\n"
                                + message
                            )
                        }
                    ]
                }
            ]
        )

        answer = get_output_text(response)

        return jsonify({
            "success": True,
            "answer": answer
        })

    except Exception as error:
        logger.exception("Error en Lind Tutor")
        return jsonify({
            "error": f"Lind Tutor no pudo responder: {str(error)}"
        }), 500


@app.route("/api/delete-document", methods=["POST"])
def delete_document():
    data = request.get_json(silent=True) or {}
    document_id = data.get("document_id")

    document = documents.pop(document_id, None)

    if document:
        try:
            if client:
                client.files.delete(document["file_id"])
        except Exception:
            logger.warning("No se pudo eliminar el archivo remoto.")

    return jsonify({"success": True})


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "El documento supera el límite permitido de 20 MB."
    }), 413


@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "No se encontró esa ruta de la API."}), 404

    return "Página no encontrada", 404


@app.errorhandler(500)
def internal_error(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Ocurrió un error interno en el servidor."}), 500

    return "Ocurrió un error interno en el servidor.", 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
