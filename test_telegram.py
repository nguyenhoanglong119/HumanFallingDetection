import requests

# 1. Khai báo Token và ID của bạn
BOT_TOKEN = "8757295614:AAE1jOKF4lt7ZB4Do-xOqS2NZwjfaNh_TiY"
CHAT_ID = "6041406631"

def send_test_message():
    print("Đang gửi tin nhắn test đến Telegram...")
    
    # URL API của Telegram để gửi tin nhắn chữ
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    
    # Nội dung tin nhắn
    payload = {
        "chat_id": CHAT_ID,
        "text": "🚨 TEST HỆ THỐNG: Bot cảnh báo té ngã Project 2 đã kết nối thành công! Thầy cô cho em 10 điểm ạ 💯"
    }
    
    try:
        # Gửi request lên server Telegram
        response = requests.post(url, data=payload)
        
        # Kiểm tra kết quả
        if response.status_code == 200:
            print("✅ THÀNH CÔNG! Hãy kiểm tra điện thoại của bạn (ting ting~)")
        else:
            print(f"❌ THẤT BẠI. Mã lỗi: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"Lỗi kết nối: {e}")

if __name__ == "__main__":
    send_test_message()