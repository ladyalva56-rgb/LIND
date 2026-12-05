
import os
import json
import logging
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from openai import OpenAI
from werkzeug.utils import secure_filename

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

# Configuración
app.secret_key = os.getenv("FLASK_SECRET_KEY", "cambia-esta-clave")
app.config["JSON_AS_ASCII"] = False

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-6.2-astra")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Historial temporal de archivos para esta versión inicial.
# Para producción, utiliza una base de datos y autenticación.
documents = {}

ALLOWED_EXTENSIONS = {"pdf"}


def valid_pdf(file):
    """Comprueba extensión y firma básica del PDF."""
    if not file or not file.filename:
        return False

    filename = secure_filename(file.filename)

    if "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        return False

    file.stream.seek(0)
    signature = file.stream.read(5)
    file.stream.seek(0)

    return signature == b"%PDF-"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "application": "LIND",
        "ai_configured": bool(os.getenv("OPENAI_API_KEY"))
    })


# -------------------------------------------------
# LIND ANALYZE: ANALIZAR EL DOCUMENTO PDF
# -------------------------------------------------

@app.route("/api/analyze", methods=["POST"])
def analyze_pdf():

    if "pdf" not in request.files:
        return jsonify({"error": "Por favor, selecciona un PDF."}), 400

    file = request.files["pdf"]

    if not valid_pdf(file):
        return jsonify({
            "error": "El archivo no es un PDF válido."
        }), 400

    try:
        # Subir el PDF a OpenAI
        uploaded_file = client.files.create(
            file=(secure_filename(file.filename), file.stream),
            purpose="user_data"
        )

        student_type = request.form.get(
            "studentType", "Universitario"
        )

        prompt = f"""
Eres LIND ANALYZE, un orientador académico inteligente.

Tu público son estudiantes preuniversitarios y universitarios.

Analiza cuidadosamente el documento PDF adjunto.

Tu objetivo es ayudar al estudiante a descubrir:

1. Qué temas contiene el documento.
2. Cuáles son los temas fundamentales.
3. Por dónde debería comenzar.
4. Qué conocimientos previos necesita.
5. Qué temas pueden ser más difíciles.
6. Cómo organizar su preparación para una práctica o examen.

Adapta tus recomendaciones al nivel: {student_type}.

No inventes información que no aparezca en el documento.
Si no puedes identificar algún contenido, indícalo.

Devuelve SOLAMENTE un JSON válido con esta estructura:

{{
    "title": "Título del material",
    "summary": "Resumen sencillo del documento",
    "level": "Básico, intermedio o avanzado",
    "topics": [
        {{
            "name": "Nombre del tema",
            "reason": "Por qué debe estudiarse",
            "difficulty": "Básico, intermedio o avanzado",
            "time": "20 minutos"
        }}
    ],
    "prerequisites": [
        "Conocimiento previo necesario"
    ],
    "tips": [
        "Consejo para estudiar"
    ]
}}

Incluye entre 3 y 8 temas cuando el documento lo permita.
Ordena los temas desde los fundamentos hasta los más complejos.
"""

        response = client.responses.create(
            model=MODEL,
            instructions=prompt,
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
                            "text": "Analiza este documento y crea mi ruta de aprendizaje."
                        }
                    ]
                }
            ]
        )

        # Convertir la respuesta en JSON
        raw_result = response.output_text.strip()
        raw_result = raw_result.replace("```json", "").replace("```", "").strip()

        start = raw_result.find("{")
        end = raw_result.rfind("}") + 1

        if start == -1 or end <= start:
            raise ValueError("La IA no devolvió un análisis válido.")

        analysis = json.loads(raw_result[start:end])

        # Guardar referencia temporal al archivo
        documents[uploaded_file.id] = uploaded_file.id

        return jsonify({
            "success": True,
            "fileId": uploaded_file.id,
            "analysis": analysis
        })

    except Exception as error:
        logger.exception("Error al analizar PDF")
        return jsonify({
            "error": "No pudimos analizar el documento. Inténtalo nuevamente."
        }), 500


# -------------------------------------------------
# LIND TUTOR: TUTORÍA PERSONALIZADA
# -------------------------------------------------

@app.route("/api/tutor", methods=["POST"])
def tutor():

    data = request.get_json(silent=True) or {}

    file_id = data.get("fileId")
    question = data.get("question", "").strip()
    history = data.get("history", [])

    if not file_id or file_id not in documents:
        return jsonify({
            "error": "Primero debes subir y analizar un PDF."
        }), 400

    if not question:
        return jsonify({
            "error": "Escribe una pregunta para Lind."
        }), 400

    if len(question) > 3000:
        return jsonify({
            "error": "Tu pregunta es demasiado larga."
        }), 400

    try:
        # Limitar el historial recibido
        safe_history = []

        for message in history[-8:]:
            if (
                isinstance(message, dict)
                and message.get("role") in ["user", "assistant"]
                and isinstance(message.get("content"), str)
            ):
                safe_history.append({
                    "role": message["role"],
                    "content": message["content"][:3000]
                })

        instructions = """
Eres LIND TUTOR, un tutor académico inteligente.

Tu personalidad:
- Eres paciente, cercano y motivador.
- Nunca haces sentir mal al estudiante por equivocarse.
- Explicas con palabras sencillas.
- Enseñas paso a paso.
- Utilizas ejemplos de la vida cotidiana.
- Adaptas tus explicaciones al nivel del estudiante.

Tu misión:

1. Ayudar a comprender el contenido del PDF.
2. Explicar temas desde cero cuando sea necesario.
3. Resolver ejercicios mostrando cada procedimiento.
4. Crear ejemplos similares a los del documento.
5. Hacer pequeñas preguntas para comprobar comprensión.
6. Identificar errores y explicar cómo corregirlos.
7. Animar al estudiante cuando se sienta frustrado.

REGLAS IMPORTANTES:

- Utiliza el PDF como referencia principal.
- No inventes fórmulas ni información del documento.
- Si la pregunta va más allá del PDF, aclara que estás utilizando conocimiento general.
- No des solamente respuestas: explica el razonamiento.
- Si el estudiante no entiende, intenta explicarlo de otra manera.
- Divide los temas complicados en pequeñas partes.
- No presiones al estudiante ni lo hagas sentir culpable.

Habla siempre en español claro y didáctico.

Recuerda: no eres solamente una IA que responde preguntas.
Eres un compañero de aprendizaje.
"""

        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_file",
                        "file_id": file_id
                    },
                    {
                        "type": "input_text",
                        "text": "Este es el documento que estamos estudiando. Utilízalo como referencia."
                    }
                ]
            }
        ]

        conversation.extend(safe_history)

        conversation.append({
            "role": "user",
            "content": question
        })

        response = client.responses.create(
            model=MODEL,
            instructions=instructions,
            input=conversation
        )

        answer = response.output_text

        return jsonify({
            "success": True,
            "answer": answer
        })

    except Exception as error:
        logger.exception("Error en Lind Tutor")
        return jsonify({
            "error": "Lind no pudo responder. Inténtalo nuevamente."
        }), 500


# -------------------------------------------------
# EJECUTAR SERVIDOR
# -------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "El PDF supera el límite permitido de 20 MB."
    }), 413


@app.route("/api/delete-document", methods=["POST"])
def delete_document():

    data = request.get_json(silent=True) or {}
    file_id = data.get("fileId")

    if not file_id or file_id not in documents:
        return jsonify({"success": True})

    try:
        client.files.delete(file_id)
        documents.pop(file_id, None)

        return jsonify({"success": True})

    except Exception:
        logger.exception("Error al eliminar documento")
        return jsonify({
            "error": "No se pudo eliminar el documento."
        }), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
