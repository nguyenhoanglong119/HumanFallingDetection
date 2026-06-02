import cv2
import requests
import threading

BOT_TOKEN = "8757295614:AAE1jOKF4lt7ZB4Do-xOqS2NZwjfaNh_TiY"
CHAT_ID = "6041406631"

class AlertManager:
    # Nhận cấu hình từ thanh Sidebar của Web
    def __init__(self, min_fall_frames=1, min_lying_frames=2):
        self.min_fall_count = min_fall_frames
        self.min_lying_count = min_lying_frames

        self.fall_count = 0
        self.lying_count = 0
        self.has_fallen = False
        self.is_alerted = False

    def update(self, class_id, frame):
        just_triggered = False  # Biến cờ báo hiệu khoảnh khắc gửi tin nhắn

        if class_id == 1:  # FALLING
            self.fall_count += 1
            self.lying_count = 0
            if self.fall_count >= self.min_fall_count:
                self.has_fallen = True
                self.is_alerted = False
                
        elif class_id == 2:  # LYING
            self.fall_count = 0
            self.lying_count += 1
            if self.has_fallen and self.lying_count >= self.min_lying_count and not self.is_alerted:
                self.trigger_alert(frame)
                self.is_alerted = True
                self.has_fallen = False
                just_triggered = True  # Ghi nhận khoảnh khắc báo động!
                
        else:  # NORMAL
            self.fall_count = 0
            self.lying_count = 0
            self.has_fallen = False

        return just_triggered  # Trả về cho Web biết để cộng số đếm

    def trigger_alert(self, frame):
        print("\n" + "!"*50)
        print("🚨 PHÁT HIỆN TÉ NGÃ! ĐANG GỬI CẢNH BÁO TỚI TELEGRAM... 🚨")
        print("!"*50 + "\n")
        
        img_path = "alert_evidence.jpg"
        cv2.imwrite(img_path, frame)
        threading.Thread(target=self._send_telegram_photo, args=(img_path,)).start()

    def _send_telegram_photo(self, img_path):
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
        caption = "🚨 CẢNH BÁO KHẨN CẤP: Phát hiện té ngã! Đề nghị kiểm tra ngay!"
        try:
            with open(img_path, "rb") as img:
                payload = {"chat_id": CHAT_ID, "caption": caption}
                requests.post(url, data=payload, files={"photo": img})
            print("✅ Đã gửi hình ảnh thành công tới điện thoại!")
        except Exception as e:
            print(f"❌ Lỗi khi gửi Telegram: {e}")