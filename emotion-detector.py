"""
Detector de Emociones en Tiempo Real
=====================================
Detecta emociones faciales usando DeepFace + OpenCV
y muestra una frase motivacional según la emoción detectada.

Instalación:
    pip install deepface opencv-python tf-keras

Uso:
    python emotion_detector.py
    Presiona 'q' para salir.
"""

import cv2
import numpy as np
from deepface import DeepFace
import time
import textwrap

# ─────────────────────────────────────────────
#  Frases por emoción (lista para rotar)
# ─────────────────────────────────────────────
EMOTION_DATA = {
    "happy": {
        "label": "FELIZ 😊",
        "color": (0, 220, 100),
        "phrases": [
            "¡Tu sonrisa ilumina el mundo!",
            "La felicidad es contagiosa, ¡compártela!",
            "¡Hoy es un gran día para ti!",
            "¡Sigue brillando así!",
        ],
    },
    "sad": {
        "label": "TRISTE 😢",
        "color": (200, 100, 50),
        "phrases": [
            "Las tormentas también pasan... ánimo.",
            "Está bien no estar bien. Esto también pasará.",
            "Eres más fuerte de lo que crees.",
            "Después de la lluvia, siempre sale el sol.",
        ],
    },
    "angry": {
        "label": "ENOJADO 😠",
        "color": (0, 0, 220),
        "phrases": [
            "Respira profundo... todo tiene solución.",
            "La calma es tu mayor superpoder.",
            "Cuenta hasta diez y libera esa tensión.",
            "El enojo consume energía, ¡úsala mejor!",
        ],
    },
    "surprise": {
        "label": "SORPRENDIDO 😲",
        "color": (0, 180, 255),
        "phrases": [
            "¡La vida siempre tiene algo nuevo!",
            "Las sorpresas hacen la vida interesante.",
            "¡Cada día trae algo inesperado!",
            "¡Wow! La vida nunca deja de asombrar.",
        ],
    },
    "fear": {
        "label": "MIEDOSO 😨",
        "color": (180, 50, 180),
        "phrases": [
            "El coraje no es ausencia de miedo, sino enfrentarlo.",
            "Tú puedes con esto. Un paso a la vez.",
            "Los valientes también sienten miedo.",
            "Del otro lado del miedo está tu libertad.",
        ],
    },
    "disgust": {
        "label": "DISGUSTADO 🤢",
        "color": (30, 140, 30),
        "phrases": [
            "No todo tiene que gustarte, y está bien.",
            "Establece tus límites con confianza.",
            "Tu criterio define tu carácter.",
            "Saber lo que no quieres también es sabiduría.",
        ],
    },
    "neutral": {
        "label": "NEUTRAL 😐",
        "color": (160, 160, 160),
        "phrases": [
            "La tranquilidad interior es una fortaleza.",
            "Un estado de calma es la base del éxito.",
            "La serenidad es un estado poderoso.",
            "Estar en paz contigo mismo es un regalo.",
        ],
    },
}

# ─────────────────────────────────────────────
#  Utilidades de dibujo
# ─────────────────────────────────────────────

def draw_rounded_rect(img, x1, y1, x2, y2, color, radius=15, thickness=-1, alpha=0.6):
    """Dibuja un rectángulo redondeado semitransparente."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.circle(overlay, (x1 + radius, y1 + radius), radius, color, thickness)
    cv2.circle(overlay, (x2 - radius, y1 + radius), radius, color, thickness)
    cv2.circle(overlay, (x1 + radius, y2 - radius), radius, color, thickness)
    cv2.circle(overlay, (x2 - radius, y2 - radius), radius, color, thickness)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def put_text_with_shadow(img, text, pos, font, scale, color, thickness=1):
    """Escribe texto con sombra para mejor legibilidad."""
    x, y = pos
    # sombra
    cv2.putText(img, text, (x + 2, y + 2), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    # texto principal
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def wrap_text(text, max_width, font, scale, thickness):
    """Divide el texto en líneas que quepan en max_width píxeles."""
    words = text.split()
    lines, current = [], ""
    for word in words:
        test = (current + " " + word).strip()
        (w, _), _ = cv2.getTextSize(test, font, scale, thickness)
        if w <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


# ─────────────────────────────────────────────
#  Estado global de la detección
# ─────────────────────────────────────────────
class EmotionState:
    def __init__(self):
        self.current_emotion = "neutral"
        self.confidence = 0.0
        self.phrase_index = 0
        self.last_phrase_change = time.time()
        self.phrase_interval = 4.0        # segundos entre frases
        self.last_analysis_time = 0.0
        self.analysis_interval = 0.5      # analizar cada 0.5 s
        self.frame_counter = 0
        self.face_detected = False
        self.all_emotions: dict = {}

    def update(self, emotion: str, confidence: float, all_emotions: dict):
        if emotion != self.current_emotion:
            self.phrase_index = 0
            self.last_phrase_change = time.time()
        self.current_emotion = emotion
        self.confidence = confidence
        self.all_emotions = all_emotions
        self.face_detected = True

        # Rotar frase cada N segundos
        now = time.time()
        phrases = EMOTION_DATA.get(emotion, EMOTION_DATA["neutral"])["phrases"]
        if now - self.last_phrase_change >= self.phrase_interval:
            self.phrase_index = (self.phrase_index + 1) % len(phrases)
            self.last_phrase_change = now

    def get_phrase(self) -> str:
        data = EMOTION_DATA.get(self.current_emotion, EMOTION_DATA["neutral"])
        return data["phrases"][self.phrase_index % len(data["phrases"])]

    def get_color(self):
        return EMOTION_DATA.get(self.current_emotion, EMOTION_DATA["neutral"])["color"]

    def get_label(self) -> str:
        return EMOTION_DATA.get(self.current_emotion, EMOTION_DATA["neutral"])["label"]


# ─────────────────────────────────────────────
#  Renderizado del HUD
# ─────────────────────────────────────────────

def draw_hud(frame, state: EmotionState, face_region=None):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = state.get_color()

    # ── Rectángulo de la cara ──────────────────
    if face_region and state.face_detected:
        x, y, fw, fh = face_region
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
        # Etiqueta de emoción sobre la cara
        label = state.get_label()
        (lw, lh), _ = cv2.getTextSize(label, font, 0.75, 2)
        label_y = max(y - 10, lh + 10)
        draw_rounded_rect(frame, x, label_y - lh - 8, x + lw + 12, label_y + 4,
                          color, radius=8, alpha=0.7)
        put_text_with_shadow(frame, label, (x + 6, label_y), font, 0.75, (255, 255, 255), 2)

    # ── Panel inferior – frase motivacional ───
    panel_h = 80
    draw_rounded_rect(frame, 10, h - panel_h - 10, w - 10, h - 10,
                      (20, 20, 20), radius=12, alpha=0.75)

    phrase = state.get_phrase()
    max_w = w - 60
    lines = wrap_text(phrase, max_w, font, 0.65, 1)
    total_h = len(lines) * 26
    start_y = h - panel_h // 2 - total_h // 2 + 10
    for i, line in enumerate(lines):
        (lw, _), _ = cv2.getTextSize(line, font, 0.65, 1)
        put_text_with_shadow(frame, line, ((w - lw) // 2, start_y + i * 26),
                             font, 0.65, (255, 255, 255), 1)

    # ── Barra de confianza ─────────────────────
    bar_x, bar_y, bar_w, bar_h = 15, h - panel_h - 45, 200, 14
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    filled = int(bar_w * min(state.confidence, 1.0))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), color, -1)
    put_text_with_shadow(frame, f"Confianza: {state.confidence*100:.0f}%",
                         (bar_x, bar_y - 6), font, 0.45, (220, 220, 220), 1)

    # ── Mini barras de todas las emociones ────
    if state.all_emotions:
        mini_x = w - 160
        mini_y = 15
        cv2.rectangle(frame, (mini_x - 8, mini_y - 8),
                      (w - 8, mini_y + len(state.all_emotions) * 22 + 8),
                      (20, 20, 20), -1)
        for idx, (em, score) in enumerate(sorted(state.all_emotions.items(),
                                                  key=lambda x: x[1], reverse=True)):
            ey = mini_y + idx * 22
            bar_len = int(140 * min(score / 100, 1.0))
            em_color = EMOTION_DATA.get(em, EMOTION_DATA["neutral"])["color"]
            cv2.rectangle(frame, (mini_x, ey + 6), (mini_x + bar_len, ey + 16), em_color, -1)
            put_text_with_shadow(frame, em[:3].upper(), (mini_x - 30, ey + 16),
                                 font, 0.38, (200, 200, 200), 1)

    # ── Instrucción de salida ──────────────────
    put_text_with_shadow(frame, "Presiona 'Q' para salir", (10, 25),
                         font, 0.5, (200, 200, 200), 1)

    # ── Sin cara ──────────────────────────────
    if not state.face_detected:
        msg = "No se detecta ninguna cara"
        (mw, _), _ = cv2.getTextSize(msg, font, 0.8, 2)
        put_text_with_shadow(frame, msg, ((w - mw) // 2, h // 2),
                             font, 0.8, (0, 180, 255), 2)


# ─────────────────────────────────────────────
#  Bucle principal
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  Detector de Emociones en Tiempo Real")
    print("  Iniciando cámara... por favor espera.")
    print("=" * 55)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] No se pudo abrir la cámara.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    state = EmotionState()
    face_region = None

    print("[INFO] Cámara lista. Ventana abierta.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] No se pudo leer el frame.")
            break

        frame = cv2.flip(frame, 1)          # efecto espejo
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detección rápida de cara con Haar (para el cuadro visual)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        if len(faces) > 0:
            face_region = tuple(max(faces, key=lambda f: f[2] * f[3]))
        else:
            face_region = None
            state.face_detected = False

        # Análisis de emoción con DeepFace (no en cada frame)
        now = time.time()
        if now - state.last_analysis_time >= state.analysis_interval:
            state.last_analysis_time = now
            try:
                results = DeepFace.analyze(
                    frame,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True,
                )
                if isinstance(results, list):
                    result = results[0]
                else:
                    result = results

                dominant = result.get("dominant_emotion", "neutral")
                all_em   = result.get("emotion", {})
                confidence = all_em.get(dominant, 0) / 100.0
                state.update(dominant, confidence, all_em)

            except Exception as e:
                state.face_detected = False

        # Dibujar HUD
        draw_hud(frame, state, face_region)

        cv2.imshow("Detector de Emociones", frame)
        state.frame_counter += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Programa finalizado.")


if __name__ == "__main__":
    main()