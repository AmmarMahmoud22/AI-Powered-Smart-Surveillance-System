import cv2
import face_recognition
import numpy as np
from ultralytics import YOLO
import os

# --- 1. إعدادات الهوية (Known Faces) ---
known_face_encodings = []
known_face_names = []

try:
    # تحميل الصورة من الفولدر اللي جهزته
    image_path = "photo/ammar.jpg"
    if os.path.exists(image_path):
        ammar_image = face_recognition.load_image_file(image_path)
        ammar_encoding = face_recognition.face_encodings(ammar_image)[0]
        known_face_encodings.append(ammar_encoding)
        known_face_names.append("Ammar")
        print("✅ تم تحميل بيانات عمار بنجاح")
    else:
        print("❌ تحذير: لم يتم العثور على صورة photo/ammar.jpg")
except Exception as e:
    print(f"❌ خطأ في تحميل الصور: {e}")

# --- 2. تحميل الموديل الذكي ---
# بنستخدم v8s عشان الدقة اللي 
model = YOLO('yolov8s.pt') 

# --- 3. تشغيل الكاميرا والنافذة ---
cap = cv2.VideoCapture(0)
window_name = "Ammar AI Security System"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 800, 600)

print("🚀 السيستم يعمل الآن.. اضغط 'q' للخروج الآمن")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # التتبع باستخدام BoTSORT لثبات الـ ID
    results = model.track(frame, persist=True, tracker="botsort.yaml", device=0, verbose=False, classes=[0])

    # رسم الواجهة الاحترافية (LIVE)
    cv2.putText(frame, "LIVE - SECURE MODE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().tolist()

        # تحسين الأداء: تصغير الفريم للتعرف على الوش فقط
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for box, obj_id in zip(boxes, ids):
            x1, y1, x2, y2 = box
            name = "STRANGER"
            color = (0, 0, 255) # أحمر للغريب

            if len(face_encodings) > 0:
                for face_encoding in face_encodings:
                    matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.45)
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                    best_match_index = np.argmin(face_distances)
                    
                    if matches[best_match_index] and face_distances[best_match_index] < 0.4:
                        name = "Ammar"
                        color = (0, 255, 0) # أخضر لو انا
                        break

            # --- إضافة منطق التحذير هنا ---
            if name == "STRANGER":
                # 1. رسم مستطيل شفاف خلف التحذير عشان يبان
                cv2.rectangle(frame, (20, 100), (450, 150), (0, 0, 0), -1) 
                # 2. كتابة رسالة التحذير على الشاشة
                cv2.putText(frame, "⚠️ WARNING: UNKNOWN ACCESS", (30, 135), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
                # 3. طباعة التحذير في الـ Terminal
                print(f"🚨 ALERT: Unknown Person (ID:{obj_id}) detected at the door!")

            # رسم المربع حول الشخص
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"Ammar (Dist:{face_distances[best_match_index]:.2f})" if name == "Ammar" else "!! STRANGER !!"
            cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            # إضافة الـ Distance للملصق عشان تشوف الدقة في الـ البرزنتيشن
            if name == "Ammar":
                label = f"Ammar (Dist:{face_distances[best_match_index]:.2f})"
            else:
                label = "STRANGER"
            
            cv2.putText(frame, label, (int(x1), int(y1) - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
        cv2.putText(frame, f"Faces Count: {len(ids)}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    else:
        cv2.putText(frame, "Faces Count: 0", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow(window_name, frame)

    # الخروج الآمن بـ 'q' أو بقفل النافذة
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        break

# تنظيف الذاكرة وقفل الكاميرا
cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)
print("✅ تم إغلاق النظام بأمان")