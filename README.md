Red / Blue Vision Toolkit
=========================

Giải pháp demo xử lý video thời gian thực bằng PySide6, OpenCV và YOLOv8, bao gồm:

- `processing_app.py`: ứng dụng chính hiển thị GUI, stream camera/video, chuyển đổi backend OpenCV ↔ YOLOv8, kết hợp Selenium để điều khiển web panel bên ngoài.
- `web_panel_solution.py`: panel web nhúng bằng `QWebEngineView`, dùng để thay thế việc mở Chrome độc lập.
- `opencv_data_collector_region.py`: công cụ thu thập khung hình để gắn nhãn hoặc xây bộ dữ liệu.
- `resources/`: chứa icon và trọng số YOLO (`resources/yolov8/best.pt`).

## Yêu cầu hệ thống

- Python 3.10.x (khuyên dùng 64-bit). PySide6 và torch 2.1.0 hoạt động ổn định nhất trên phiên bản này.
- Windows 10 trở lên với GPU driver cập nhật nếu chạy YOLO trên GPU.
- Microsoft Visual C++ Redistributable + WebView2 Runtime (để Qt WebEngine hoạt động trơn tru).

## Thiết lập môi trường

```powershell
cd D:\2_working\red_blue-main\red_blue-main
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Lưu ý: lần đầu cài đặt sẽ tải torch, ultralytics, PySide6 (~3 GB). Nên giữ kết nối mạng ổn định.

## Cách chạy nhanh

### 1. Ứng dụng xử lý video (`processing_app.py`)

```powershell
python processing_app.py
```

- Mặc định chạy demo camera ảo. Vào phần thiết lập trong GUI để chọn nguồn camera (`0`, `1`, …) hoặc đường dẫn file/video RTSP.
- Với YOLO, trỏ đến file trọng số (mặc định `resources/yolov8/best.pt` hoặc bất kỳ `.pt` nào) và chọn thiết bị (`cpu`, `0` cho GPU).
- File log ghi tại `log.txt` cùng thư mục chạy (hữu ích khi đóng gói exe).

### 2. Panel web nhúng (`web_panel_solution.py`)

```powershell
python web_panel_solution.py
```

- Mở cửa sổ chứa thanh điều hướng và QWebEngineView.
- Có thể sử dụng độc lập hoặc nhập khẩu vào ứng dụng lớn hơn bằng `from web_panel_solution import WebPanel`.

### 3. Thu thập dữ liệu (`opencv_data_collector_region.py`)

```powershell
python opencv_data_collector_region.py
```

- Cấu hình vùng / nguồn video trong script, khi chạy sẽ lưu từng khung hình về thư mục bạn chỉ định để làm dữ liệu huấn luyện.

## Cấu trúc thư mục

```
red_blue-main/
├── processing_app.py          # Ứng dụng PySide6 chính + logic YOLO/OpenCV
├── web_panel_solution.py      # Panel trình duyệt nhúng
├── opencv_data_collector_region.py
├── qt_core.py                 # Tiện ích bọc PySide6/Qt
├── requirements.txt
├── resources/
│   ├── icons/                 # Icon cho GUI
│   └── yolov8/best.pt         # Trọng số YOLO mẫu
└── README.md
```

> Repo phát triển hướng tới việc đóng gói bằng PyInstaller (`pyinstaller` và `auto-py-to-exe` đã có trong requirements). Khi build, nhớ bundle `resources/` và trọng số YOLO đi kèm.

## Gợi ý tiếp theo

- Tùy biến giao diện: xem lại `qt_core.py` và các widget tùy chỉnh trong thư mục `gui` (nếu bạn đã tải đầy đủ).
- Huấn luyện lại YOLO: thay `best.pt` bằng model tự huấn luyện, chỉnh `set_yolo_weights`.
- Nếu cần giám sát nhiều nguồn, có thể nhân bản `VideoProcessingThread` và quản lý qua splitter `gui.widgets.py_splitter`.
