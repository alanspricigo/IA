import os
import time
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Caminho do modelo baseado na localização do script
HERE = os.path.dirname(__file__)
MODEL_PATH = os.path.abspath(os.path.join(HERE, "..", "models", "hand_landmarker.task"))

# Índices oficiais (0..20): 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky
# Ponta (tip): 4,8,12,16,20 | PIP: 6,10,14,18 | Polegar usa IP (3) como referência
# (conforme modelo oficial MediaPipe). :contentReference[oaicite:2]{index=2}
TIP = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
PIP = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}
THUMB_IP = 3

def draw_points(frame_bgr, landmarks):
    h, w = frame_bgr.shape[:2]
    for lm in landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame_bgr, (x, y), 3, (0, 255, 0), -1)

def get_handedness_label(result):
    # Resultado traz handedness em "Categories" (Left/Right). :contentReference[oaicite:3]{index=3}
    if not result.handedness:
        return None
    # result.handedness[0] -> lista de categorias; pegamos a mais provável (primeira)
    cat0 = result.handedness[0][0]
    # dependendo da versão, pode ser category_name ou category_name via atributo
    return getattr(cat0, "category_name", None) or getattr(cat0, "categoryName", None)

def fingers_state(landmarks, handedness_label):
    """
    Retorna (states_dict, mask_int)
    mask bits: bit0 thumb, bit1 index, bit2 middle, bit3 ring, bit4 pinky
    """
    lm = landmarks

    # 4 dedos: tip acima do PIP (y menor) => dedo estendido
    idx_up   = lm[TIP["index"]].y  < lm[PIP["index"]].y
    mid_up   = lm[TIP["middle"]].y < lm[PIP["middle"]].y
    ring_up  = lm[TIP["ring"]].y   < lm[PIP["ring"]].y
    pinky_up = lm[TIP["pinky"]].y  < lm[PIP["pinky"]].y

    # Polegar: depende da mão (Left/Right).
    # Regra simples: polegar “pra fora” quando tip.x está do lado correto do IP.x
    # (se ficar invertido por causa do flip/câmera, eu te digo como inverter em 1 linha).
    thumb_tip_x = lm[TIP["thumb"]].x
    thumb_ip_x  = lm[THUMB_IP].x

    if handedness_label == "Right":
        thumb_up = thumb_tip_x > thumb_ip_x
    elif handedness_label == "":
        thumb_up = thumb_tip_x < thumb_ip_x
    else:
        # fallback se não vier handedness
        thumb_up = abs(thumb_tip_x - thumb_ip_x) > 0.02

    states = {
        "thumb": bool(thumb_up),
        "index": bool(idx_up),
        "middle": bool(mid_up),
        "ring": bool(ring_up),
        "pinky": bool(pinky_up),
    }

    mask = 0
    if states["thumb"]:  mask |= 1 << 0
    if states["index"]:  mask |= 1 << 1
    if states["middle"]: mask |= 1 << 2
    if states["ring"]:   mask |= 1 << 3
    if states["pinky"]:  mask |= 1 << 4

    return states, mask

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Não consegui abrir a câmera (tente 0/1/2).")

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1
    )

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # espelhado
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            text_lines = ["SEM MAO"]
            if result.hand_landmarks:
                lms = result.hand_landmarks[0]
                draw_points(frame, lms)

                label = get_handedness_label(result) or "?"
                states, mask = fingers_state(lms, label)

                text_lines = [
                    f"Hand: {label}",
                    f"Polegar : {int(states['thumb'])}",
                    f"Indicador: {int(states['index'])}",
                    f"Medio   : {int(states['middle'])}",
                    f"Anelar  : {int(states['ring'])}",
                    f"Minimo  : {int(states['pinky'])}",
                    f"mask={mask:05b} ({mask})",
                ]

            y = 30
            for line in text_lines:
                cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                y += 30

            cv2.imshow("Hand (all fingers)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
