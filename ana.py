import cv2
import time
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import math
import json
import time
import threading
import importlib

try:
    _websockets_sync_server = importlib.import_module("websockets.sync.server")
    serve = _websockets_sync_server.serve
    broadcast = _websockets_sync_server.broadcast
except ModuleNotFoundError as hata:
    raise RuntimeError(
        "WebSocket modülü eksik. Yüklemek için: pip install -U websockets"
    ) from hata

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Kamera açılamadı.")

cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
print("Kamera açıldı.")

onceki = time.perf_counter()
baslangic = time.perf_counter()

GIRIS_ESIGI = 0.25
CIKIS_ESIGI = 0.40

ALFA = 0.5
dondurme_noktasi = None
yumruk_var = False
like_baslangic = None
like_tetiklendi = False
son_sifirlama = 0.0
SIFIRLAMA_SURESI = 1.0
SIFIRLAMA_BEKLEME = 2.0
cimdik = {"Left": False, "Right": False}
onceki_zoom_mesafe = None

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

hand_options = vision.HandLandmarkerOptions(
    base_options = mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode = vision.RunningMode.VIDEO,
    num_hands=2
    )

landmarker = vision.HandLandmarker.create_from_options(hand_options)

def cimdik_orani(points):
    oran = math.dist(points[4], points[8]) / math.dist(points[0], points[9])
    return oran

def isleyici(websocket):
    print("Tarayıcı bağlandı.")
    for mesaj in websocket:
        print("Tarayıcıdan gelen: ", mesaj)
    print("Tarayıcı ayrıldı.")

sunucu = serve(isleyici, "localhost", 8765)
threading.Thread(target=sunucu.serve_forever, daemon=True).start()

hata_sayaci = 0

while True:
    try:
        ret, frame = cap.read()
    except cv2.error as hata:
        print("Bozuk kare atlandı: ", hata)
        hata_sayaci += 1
        continue
    
    if not ret or frame is None or frame.shape != (480, 640, 3):
        hata_sayaci += 1
        print(f"Geçersiz kare veya boyut atlandı. Hata sayacı: {hata_sayaci}")
        continue
    
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    zaman_ms = int((time.perf_counter() - baslangic)*1000)
    sonuc = landmarker.detect_for_video(mp_frame, zaman_ms)

    h, w = frame.shape[:2]
    cimdik_durumu = []

    yumruk_var = False
    like_var = False
    imlec_konum = None
    for idx, handLms in enumerate(sonuc.hand_landmarks):
        points = [(int(point.x * w), int(point.y * h)) for point in handLms]
        hand_label = sonuc.handedness[idx][0].category_name
        onceki_durum = cimdik[hand_label]
        oran = cimdik_orani(points)

        if not onceki_durum and oran < GIRIS_ESIGI:
            yeni = True
        elif onceki_durum and oran > CIKIS_ESIGI:
            yeni = False
        else:
            yeni = onceki_durum
        cimdik[hand_label] = yeni
        
        cv2.circle(frame, points[4], 5, (0, 0, 255), -1)
        cv2.circle(frame, points[8], 5, (255, 255, 255), -1)

        durum = "CIMDIK" if yeni else "ACIK"
        if yeni:
            cx = (handLms[4].x + handLms[8].x) / 2
            cy = (handLms[4].y + handLms[8].y) / 2
            cimdik_durumu.append((cx, cy))

        cv2.putText(frame, f"{durum}", points[0], cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (0,0,255), 2)
            cv2.circle(frame, points[start], 5, (0, 255, 0), -1)
            cv2.circle(frame, points[end], 5, (0, 255, 0), -1)

        isaret_kapali = math.dist(points[0], points[8]) < math.dist(points[0], points[6])
        orta_kapali = math.dist(points[0], points[12]) < math.dist(points[0], points[10])
        yuzuk_kapali = math.dist(points[0], points[16]) < math.dist(points[0], points[14])
        serce_kapali = math.dist(points[0], points[20]) < math.dist(points[0], points[18])
        isaret_acik = not isaret_kapali

        if isaret_acik and orta_kapali and yuzuk_kapali and serce_kapali:
            imlec_konum = (handLms[8].x, handLms[8].y)
            cv2.circle(frame, points[8], 10, (255, 255, 0), 2)
            cv2.putText(frame, "ONE", (points[0][0], points[0][1] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        el_boyu = math.dist(points[0], points[9])
        basparmak_uzakligi = math.dist(points[4], points[5])

        basparmak_yukari = (
            (points[4][1] < points[3][1])
            and points[4][1] < points[5][1]
            and (basparmak_uzakligi / el_boyu) > 0.6
        )

        if isaret_kapali and orta_kapali and yuzuk_kapali and serce_kapali and basparmak_yukari:
            like_var = True
            cv2.putText(frame, "LIKE", (points[0][0], points[0][1] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        elif isaret_kapali and orta_kapali and yuzuk_kapali:
            yumruk_var = True
            cv2.putText(frame, "YUMRUK", (points[0][0], points[0][1] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    simdi_zaman = time.perf_counter()
    
    if like_var:
        onceki_zoom_mesafe = None
        if dondurme_noktasi is not None:
            broadcast(sunucu.connections, json.dumps({"tur":"birak"}))
            dondurme_noktasi = None
        if like_baslangic is None:
            like_baslangic = simdi_zaman
        
        tutma_suresi = simdi_zaman - like_baslangic
        if (tutma_suresi >= SIFIRLAMA_SURESI and not like_tetiklendi and (simdi_zaman - son_sifirlama) >= SIFIRLAMA_BEKLEME):
            broadcast(sunucu.connections, json.dumps({
                "tur":"bakis",
                "ad":"Turkiye",
                "lat": 39.0,
                "lng": 35.0,
                "altitude": 2.5
            }))
            like_tetiklendi = True
            son_sifirlama = simdi_zaman
    elif yumruk_var:
        like_baslangic = None
        like_tetiklendi = False
        onceki_zoom_mesafe = None
        if dondurme_noktasi is not None:
            broadcast(sunucu.connections, json.dumps({"tur":"birak"}))
            dondurme_noktasi = None
        broadcast(sunucu.connections, json.dumps({"tur":"duraklat"}))
    elif len(cimdik_durumu) == 1:
        like_baslangic = None
        like_tetiklendi = False
        onceki_zoom_mesafe = None
        x, y = cimdik_durumu[0]
        if dondurme_noktasi is None:
            dondurme_noktasi = (x, y)
        else:
            yeni_nokta = (ALFA * x + (1-ALFA) * dondurme_noktasi[0], ALFA * y + (1-ALFA) * dondurme_noktasi[1])
            dx = yeni_nokta[0] - dondurme_noktasi[0]
            dy = yeni_nokta[1] - dondurme_noktasi[1]
            dondurme_noktasi = yeni_nokta

            mesaj = json.dumps({
                "tur": "dondur",
                "dx" : dx,
                "dy": dy
            })
            broadcast(sunucu.connections, mesaj)
    elif len(cimdik_durumu) == 2:
        like_baslangic = None
        like_tetiklendi = False
        if dondurme_noktasi is not None:
            broadcast(sunucu.connections, json.dumps({"tur":"birak"}))
            dondurme_noktasi = None
        
        p1, p2 = cimdik_durumu[0], cimdik_durumu[1]
        mesafe = math.dist(p1, p2)
        
        if onceki_zoom_mesafe is None:
            onceki_zoom_mesafe = mesafe
        else:
            yumusak_mesafe = ALFA * mesafe + (1 - ALFA) * onceki_zoom_mesafe
            delta = yumusak_mesafe - onceki_zoom_mesafe
            onceki_zoom_mesafe = yumusak_mesafe

            mesaj = json.dumps({
                "tur":"zoom",
                "delta": delta
            })
            broadcast(sunucu.connections, mesaj)
    elif imlec_konum is not None:
        like_baslangic = None
        like_tetiklendi = False
        onceki_zoom_mesafe = None
        if dondurme_noktasi is not None:
            broadcast(sunucu.connections, json.dumps({"tur":"birak"}))
            dondurme_noktasi = None

        broadcast(sunucu.connections, json.dumps({
            "tur":"imlec",
            "x": imlec_konum[0],
            "y": imlec_konum[1]
        }))
    else:
        onceki_zoom_mesafe = None
        if dondurme_noktasi is not None:
            mesaj = json.dumps({"tur":"birak"})
            broadcast(sunucu.connections, mesaj)
            dondurme_noktasi = None


    simdi = time.perf_counter()
    fps = 1 / (simdi-onceki)
    onceki = simdi
    cv2.putText(frame, "FPS: " + str(round(fps, 3)), (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, "Number of Hands: " + str(len(sonuc.hand_landmarks)), (10,50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


    basari, tampon = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if basari:
        broadcast(sunucu.connections, tampon.tobytes())



    
    cv2.imshow("frame", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

try:
    cap.release()
finally:
    landmarker.close()
    sunucu.shutdown()
    cv2.destroyAllWindows()

