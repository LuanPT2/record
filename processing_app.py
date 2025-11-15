#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import os
import cv2
import numpy as np
import threading
import time
from datetime import datetime
from qt_core import *
from gui.core.functions import Functions
from gui.widgets.py_splitter import PySplitter
from ultralytics import YOLO
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# Phát hiện GPU
try:
    import torch
except Exception:
    torch = None

# Guard môi trường exe và logging nhẹ
SAFE_FROZEN = getattr(sys, 'frozen', False)
def log_runtime(msg: str):
    try:
        base = os.path.dirname(sys.executable) if SAFE_FROZEN else os.getcwd()
        path = os.path.join(base, 'log.txt')
        with open(path, 'a', encoding='utf-8') as f:
            f.write(f"[processing_app] {time.strftime('%Y-%m-%d %H:%M:%S')} - {msg}\n")
    except Exception:
        pass


class VideoProcessingThread(QThread):
    """Thread xử lý video với OpenCV hoặc YOLOv8"""

    frame_processed = Signal(np.ndarray)
    stats_updated = Signal(dict)
    yolo_ready = Signal(list)  # gửi danh sách tên lớp của model YOLO

    def __init__(self):
        super().__init__()
        # Trạng thái chung
        self.running = False
        self.video_source = None
        self.scale_factor = 0.5
        self.processing_fps = 30
        self.frame_count = 0
        self.start_time = time.time()

        # Backend: 'opencv' | 'yolov8'
        self.backend = 'opencv'

        # YOLOv8
        self.yolo_model = None
        self.yolo_weights = 'yolov8n.pt'
        self.yolo_device = 'cpu'
        self.yolo_conf = 0.6
        self.yolo_iou = 0.5
        self.yolo_imgsz = 640
        self.yolo_classes = None  # list[int] hoặc None
        self.selected_class_id = None
        self.selected_class_name = 'Tất cả'
        self.yolo_names = None  # list tên lớp

        # Theo dõi kết quả lần gần nhất
        self.last_detections_total = 0
        self.last_selected_class_count = 0
        self.last_detected_class_names = []

        # Lazy init cờ
        self._need_yolo_init = False

    # ==== Thiết lập tham số chung ====
    def set_video_source(self, source):
        self.video_source = source

    def set_scale_factor(self, factor):
        self.scale_factor = factor

    def set_processing_fps(self, fps):
        self.processing_fps = fps

    # ==== Backend & YOLO ====
    def set_backend(self, backend: str):
        """'opencv' hoặc 'yolov8'"""
        self.backend = backend
        if backend == 'yolov8':
            self._need_yolo_init = True

    def set_confidence_threshold(self, conf: float):
        """Conf 0..1 cho YOLOv8 (dùng từ slider threshold)"""
        self.yolo_conf = conf

    def set_yolo_weights(self, weights_path: str):
        self.yolo_weights = weights_path
        # nếu đang chạy YOLO, đánh dấu cần init lại
        if self.backend == 'yolov8':
            self._need_yolo_init = True
            self.yolo_model = None

    def set_yolo_device(self, device: str):
        """'cpu' hoặc '0' (GPU)"""
        self.yolo_device = device
        if self.backend == 'yolov8':
            self._need_yolo_init = True
            self.yolo_model = None

    def set_selected_class_by_name(self, name: str):
        """Chọn lớp cần theo dõi (hoặc 'Tất cả')"""
        self.selected_class_name = name
        if name == 'Tất cả' or not self.yolo_names:
            self.selected_class_id = None
            self.yolo_classes = None
        else:
            try:
                idx = self.yolo_names.index(name)
                self.selected_class_id = idx
                self.yolo_classes = [idx]
            except ValueError:
                self.selected_class_id = None
                self.yolo_classes = None

    def _init_yolo_if_needed(self):
        if self.yolo_model is not None:
            return
        try:
            # Thiết bị
            device = self.yolo_device
            # Tự chọn GPU nếu không set, có torch và có CUDA
            if device == 'auto':
                if SAFE_FROZEN:
                    # Trong exe, ưu tiên CPU để tránh lỗi CUDA khi thiếu driver/runtime
                    device = 'cpu'
                else:
                    if (torch is not None) and torch.cuda.is_available():
                        device = '0'
                    else:
                        device = 'cpu'

            # Lưu lại thiết bị đã chọn để dùng trong predict
            self.yolo_device = device

            self.yolo_model = YOLO(self.yolo_weights)
            # Lấy danh sách lớp
            # model.names có thể là dict {id: name} hoặc list
            names = self.yolo_model.names
            if isinstance(names, dict):
                # Sắp xếp theo key tăng dần cho ổn định
                self.yolo_names = [names[i] for i in sorted(names.keys())]
            else:
                self.yolo_names = list(names)
            # Emit đến UI
            self.yolo_ready.emit(['Tất cả'] + self.yolo_names)
        except Exception as e:
            print(f"Lỗi khởi tạo YOLO: {e}")
            self.yolo_model = None

    # ==== Vòng chạy chính ====
    def run(self):
        self.running = True
        self.frame_count = 0
        self.start_time = time.time()

        # backend YOLO cần lazy init
        if self.backend == 'yolov8':
            self._init_yolo_if_needed()

        # Nếu không có source -> chạy demo
        if self.video_source is None:
            self.run_demo()
            return

        cap = cv2.VideoCapture(self.video_source)
        if not cap.isOpened():
            print("Không thể mở video source")
            return

        frame_interval = 1.0 / self.processing_fps
        last_processed_time = time.time()

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            current_time = time.time()
            if current_time - last_processed_time >= frame_interval:
                if self.backend == 'yolov8':
                    if self.yolo_model is None or self._need_yolo_init:
                        self._init_yolo_if_needed()
                        self._need_yolo_init = False

                processed_frame = self.process_frame(frame)
                self.frame_processed.emit(processed_frame)
                last_processed_time = current_time
                self.frame_count += 1

                # Stats
                elapsed_time = current_time - self.start_time
                if elapsed_time > 0:
                    fps = self.frame_count / elapsed_time
                    stats = {
                        'backend': self.backend,
                        'fps': round(fps, 2),
                        'frame_count': self.frame_count,
                        'resolution': f"{frame.shape[1]}x{frame.shape[0]}",
                        'processing_resolution': f"{int(frame.shape[1] * self.scale_factor)}x{int(frame.shape[0] * self.scale_factor)}",
                        'elapsed_time': round(elapsed_time, 2)
                    }
                    if self.backend == 'yolov8':
                        stats.update({
                            'yolo_conf': self.yolo_conf,
                            'detections_total': self.last_detections_total,
                            'selected_class': self.selected_class_name,
                            'selected_class_count': self.last_selected_class_count,
                            'detected_classes': ", ".join(
                                self.last_detected_class_names[:10]) if self.last_detected_class_names else "—"
                        })
                    self.stats_updated.emit(stats)

        cap.release()

    def run_demo(self):
        """Chạy demo khung hình giả lập"""
        width, height = 640, 480
        frame_interval = 1.0 / self.processing_fps
        while self.running:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            for i in range(height):
                color_value = int(255 * (i / height))
                frame[i, :] = [color_value // 3, color_value // 2, color_value]

            cv2.putText(frame, f"Demo Video Processing", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, f"Scale Factor: {self.scale_factor}", (50, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            cv2.putText(frame, f"Processing FPS: {self.processing_fps}", (50, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

            if self.backend == 'yolov8':
                if self.yolo_model is None or self._need_yolo_init:
                    self._init_yolo_if_needed()
                    self._need_yolo_init = False

            processed_frame = self.process_frame(frame)
            self.frame_processed.emit(processed_frame)
            self.frame_count += 1

            current_time = time.time()
            elapsed_time = current_time - self.start_time
            if elapsed_time > 0:
                fps = self.frame_count / elapsed_time
                stats = {
                    'backend': self.backend,
                    'fps': round(fps, 2),
                    'frame_count': self.frame_count,
                    'resolution': f"{width}x{height}",
                    'processing_resolution': f"{int(width * self.scale_factor)}x{int(height * self.scale_factor)}",
                    'elapsed_time': round(elapsed_time, 2)
                }
                if self.backend == 'yolov8':
                    stats.update({
                        'yolo_conf': self.yolo_conf,
                        'detections_total': self.last_detections_total,
                        'selected_class': self.selected_class_name,
                        'selected_class_count': self.last_selected_class_count,
                        'detected_classes': ", ".join(
                            self.last_detected_class_names[:10]) if self.last_detected_class_names else "—"
                    })
                self.stats_updated.emit(stats)

            time.sleep(frame_interval)

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Xử lý một frame theo backend"""
        # Resize để tối ưu
        new_w = int(frame.shape[1] * self.scale_factor)
        new_h = int(frame.shape[0] * self.scale_factor)
        resized_frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        if self.backend == 'opencv':
            # 1. blur
            blurred = cv2.GaussianBlur(resized_frame, (5, 5), 0)
            # 2. tăng sáng
            brightened = cv2.convertScaleAbs(blurred, alpha=1.2, beta=10)
            # 3. noise nhẹ
            noise = np.random.normal(0, 5, brightened.shape).astype(np.uint8)
            final_frame = cv2.add(brightened, noise)

            # Reset thống kê YOLO
            self.last_detections_total = 0
            self.last_selected_class_count = 0
            self.last_detected_class_names = []
            return final_frame

        # YOLOv8
        if self.yolo_model is None:
            # Fallback an toàn
            cv2.putText(resized_frame, "YOLO model not loaded", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return resized_frame

        try:
            results = self.yolo_model.predict(
                resized_frame,
                conf=self.yolo_conf,
                iou=self.yolo_iou,
                imgsz=self.yolo_imgsz,
                classes=self.yolo_classes,
                device=self.yolo_device,
                verbose=False
            )
            res = results[0]
            annotated = res.plot()  # BGR annotated

            # Thống kê
            boxes = getattr(res, 'boxes', None)
            total = 0
            by_class_ids = []
            if boxes is not None and hasattr(boxes, 'cls') and boxes.cls is not None:
                cls_tensor = boxes.cls
                # tolist an toàn
                try:
                    by_class_ids = [int(float(c)) for c in cls_tensor]
                except Exception:
                    by_class_ids = []
                total = len(by_class_ids)

            self.last_detections_total = total

            # tên lớp duy nhất
            if self.yolo_names:
                uniq_ids = sorted(set(by_class_ids))
                self.last_detected_class_names = [self.yolo_names[i] for i in uniq_ids if 0 <= i < len(self.yolo_names)]
            else:
                self.last_detected_class_names = []

            # đếm target class nếu có
            if (self.selected_class_id is not None) and by_class_ids:
                self.last_selected_class_count = sum(1 for i in by_class_ids if i == self.selected_class_id)
            else:
                self.last_selected_class_count = total  # nếu chọn Tất cả, count = tổng

            return annotated

        except Exception as e:
            # Ghi log và thử fallback CPU nếu đang dùng GPU
            err = str(e)
            log_runtime(f"YOLO predict error on device {self.yolo_device}: {err}")
            try:
                if self.yolo_device != 'cpu':
                    results = self.yolo_model.predict(
                        resized_frame,
                        conf=self.yolo_conf,
                        iou=self.yolo_iou,
                        imgsz=self.yolo_imgsz,
                        classes=self.yolo_classes,
                        device='cpu',
                        verbose=False
                    )
                    self.yolo_device = 'cpu'
                    res = results[0]
                    annotated = res.plot()

                    # Thống kê lại từ kết quả CPU
                    boxes = getattr(res, 'boxes', None)
                    total = 0
                    by_class_ids = []
                    if boxes is not None and hasattr(boxes, 'cls') and boxes.cls is not None:
                        try:
                            by_class_ids = [int(float(c)) for c in boxes.cls]
                        except Exception:
                            by_class_ids = []
                        total = len(by_class_ids)

                    self.last_detections_total = total
                    if self.yolo_names:
                        uniq_ids = sorted(set(by_class_ids))
                        try:
                            self.last_detected_class_names = [self.yolo_names[i] for i in uniq_ids if 0 <= i < len(self.yolo_names)]
                        except Exception:
                            self.last_detected_class_names = []
                        if self.selected_class_id is not None:
                            self.last_selected_class_count = sum(1 for i in by_class_ids if i == self.selected_class_id)
                        else:
                            self.last_selected_class_count = total
                    else:
                        self.last_detected_class_names = []
                        self.last_selected_class_count = 0

                    # Gắn nhãn để biết đang chạy fallback CPU
                    cv2.putText(annotated, "CPU fallback", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                    return annotated
            except Exception as e2:
                log_runtime(f"CPU fallback predict failed: {e2}")
            # Nếu vẫn lỗi, hiển thị thông báo nhẹ trên khung hình thay vì crash
            cv2.putText(resized_frame, "Predict error", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return resized_frame

    def stop(self):
        self.running = False

class ModernButton(QPushButton):
    """Nút bấm hiện đại với animation"""
    
    def __init__(self, text, color="#00bcd4"):
        super().__init__(text)
        self.color = color
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: {color};
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 24px;
                font-size: 14px;
                font-weight: bold;
                min-width: 120px;
            }}
            QPushButton:hover {{
                background-color: {self.lighten_color(color, 0.1)};
                transform: translateY(-1px);
            }}
            QPushButton:pressed {{
                background-color: {self.darken_color(color, 0.1)};
                transform: translateY(0px);
            }}
            QPushButton:disabled {{
                background-color: #444444;
                color: #888888;
            }}
        """)
        
    def lighten_color(self, hex_color, factor):
        """Làm sáng màu"""
        rgb = self.hex_to_rgb(hex_color)
        new_rgb = tuple(min(255, int(c + (255 - c) * factor)) for c in rgb)
        return self.rgb_to_hex(new_rgb)
        
    def darken_color(self, hex_color, factor):
        """Làm tối màu"""
        rgb = self.hex_to_rgb(hex_color)
        new_rgb = tuple(max(0, int(c * (1 - factor))) for c in rgb)
        return self.rgb_to_hex(new_rgb)
        
    def hex_to_rgb(self, hex_color):
        """Chuyển hex sang RGB"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        
    def rgb_to_hex(self, rgb):
        """Chuyển RGB sang hex"""
        return '#{:02x}{:02x}{:02x}'.format(*rgb)


class VideoDisplay(QLabel):
    """Widget hiển thị video"""
    
    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 300)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("""
            QLabel {
                background-color: #2a2a2a;
                border: 2px solid #444444;
                border-radius: 8px;
                color: white;
            }
        """)
        self.setText("Video Display")
        self.setFont(QFont("Arial", 12))
        
    def update_frame(self, frame):
        """Cập nhật frame video"""
        if frame is None:
            return
            
        # Chuyển đổi BGR sang RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Chuyển đổi numpy array thành QImage
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        q_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Scale image to fit label
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        
        self.setPixmap(scaled_pixmap)


class ModernGroupBox(QGroupBox):
    """GroupBox với style hiện đại"""
    
    def __init__(self, title):
        super().__init__(title)
        self.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                color: #ffffff;
                border: 2px solid #444444;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 10px;
                background-color: #1e1e1e;
                color: #00bcd4;
            }
        """)


class StatsTable(QTableWidget):
    """Bảng hiển thị thống kê"""
    
    def __init__(self):
        super().__init__()
        self.setColumnCount(2)
        self.setHorizontalHeaderLabels(["Thông số", "Giá trị"])

        header = self.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Interactive)
        header.setSectionResizeMode(1, QHeaderView.Stretch)

        # Đặt tỷ lệ mặc định (60% - 40%)
        self.setColumnWidth(0, int(self.width() * 0.5))

        self.setStyleSheet("""
            QTableWidget {
                background-color: #2a2a2a;
                alternate-background-color: #3a3a3a;
                selection-background-color: #00bcd4;
                color: white;
                gridline-color: #444444;
                border: 1px solid #444444;
                border-radius: 8px;
            }
            QTableWidget::item {
                padding: 8px;
                border-bottom: 1px solid #444444;
            }
            QHeaderView::section {
                background-color: #333333;
                color: #00bcd4;
                padding: 8px;
                border: none;
                font-weight: bold;
            }
        """)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setVisible(False)
        
    def update_stats(self, stats):
        """Cập nhật thống kê"""
        self.setRowCount(len(stats))
        
        row = 0
        for key, value in stats.items():
            key_item = QTableWidgetItem(key.replace('_', ' ').title())
            value_item = QTableWidgetItem(str(value))
            
            key_item.setForeground(QColor("#cccccc"))
            value_item.setForeground(QColor("#00bcd4"))
            
            self.setItem(row, 0, key_item)
            self.setItem(row, 1, value_item)
            row += 1


class VideoProcessingApp(QMainWindow):
    """Ứng dụng chính"""
    
    def __init__(self):
        super().__init__()
        self.detection_threshold = 0.6
        self.current_backend = 'opencv'
        self.setup_ui()
        self.setup_styling()
        self.setup_video_processing()
        self.setup_timers()
        self.opencv_checkbox.setChecked(True)
        self.apply_backend_from_checkboxes()
        
    def setup_ui(self):
        """Thiết lập giao diện người dùng"""
        self.setWindowTitle("AI VIDEO - PHU NGUYEN")
        self.setGeometry(100, 100, 1600, 900)  # Tăng kích thước để phù hợp tỷ lệ 6:4
        
        # Widget chính
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Layout chính
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        # Splitter chính
        self.main_splitter = PySplitter(Qt.Horizontal)
        main_layout.addWidget(self.main_splitter)

        # Khung (frame) bên trái có bo góc
        left_panel = QFrame()
        left_panel.setObjectName("leftPanel")
        left_panel.setAttribute(Qt.WA_StyledBackground, True)  # Quan trọng để nền vẽ theo stylesheet
        left_panel.setStyleSheet("""
                        #leftPanel {
                            background-color: #1f1f1f;
                            border: 2px solid #444444;
                            border-radius: 12px;
                        }
                    """)
        left_panel_layout = QVBoxLayout(left_panel)
        left_panel_layout.setContentsMargins(12, 12, 12, 12)  # chừa khoảng để thấy góc bo
        left_panel_layout.setSpacing(10)

        # Widget nội dung bên trái (giữ nguyên như bạn đang dùng)
        left_content = QWidget()
        left_layout = QVBoxLayout(left_content)
        left_layout.setContentsMargins(5, 5, 5, 5)
        left_layout.setSpacing(10)

        # Title cho video web
        web_video_label = QLabel("Video từ Web")
        web_video_label.setStyleSheet("""
                        QLabel {
                            color: #00bcd4;
                            font-size: 16px;
                            font-weight: bold;
                            margin-bottom: 5px;
                        }
                    """)
        left_layout.addWidget(web_video_label)

        # Container cho video web
        video_container = QWidget()
        video_container_layout = QVBoxLayout(video_container)
        video_container_layout.setContentsMargins(0, 0, 0, 0)
        video_container_layout.setSpacing(5)

        # Nếu muốn bo góc cả web view một cách chắc chắn, dùng lớp custom dưới (RoundedWebView)
        # self.web_view = RoundedWebView(radius=10)  # XEM lớp dưới
        self.web_view = QWebEngineView()
        self.web_view.setStyleSheet("""
                        QWebEngineView {
                            border: 2px solid #444444;
                            border-radius: 10px;
                            background-color: #2a2a2a;
                        }
                    """)
        self.web_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Cấu hình WebEngine để tăng khả năng hiển thị trang web
        try:
            settings = self.web_view.settings()
            settings.setAttribute(QWebEngineSettings.PluginsEnabled, True)
            settings.setAttribute(QWebEngineSettings.JavascriptEnabled, True)
            settings.setAttribute(QWebEngineSettings.AutoLoadImages, True)
            settings.setAttribute(QWebEngineSettings.AllowRunningInsecureContent, True)
            settings.setAttribute(QWebEngineSettings.LocalStorageEnabled, True)
            settings.setAttribute(QWebEngineSettings.LocalContentCanAccessRemoteUrls, True)
            settings.setAttribute(QWebEngineSettings.PlaybackRequiresUserGesture, False)

            profile = self.web_view.page().profile()
            profile.setHttpUserAgent(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )

            # Ghi log khi tải trang để dễ chẩn đoán
            self.web_view.loadStarted.connect(lambda: print("🌐 WebView: bắt đầu tải trang"))
            self.web_view.loadFinished.connect(lambda ok: print(f"🌐 WebView: tải xong, thành công={ok}"))
        except Exception as _webcfg_err:
            print(f"⚠️ Không thể cấu hình WebEngine: {_webcfg_err}")

        video_container_layout.addWidget(self.web_view)
        left_layout.addWidget(video_container, 1)

        # Nút điều khiển web
        web_control_layout = QHBoxLayout()
        self.load_web_btn = ModernButton("Tải Video", "#4CAF50")
        self.load_web_btn.clicked.connect(self.load_web_video)

        self.refresh_web_btn = ModernButton("Làm mới", "#FF9800")
        self.refresh_web_btn.clicked.connect(self.web_view.reload)

        web_control_layout.addWidget(self.load_web_btn)
        web_control_layout.addWidget(self.refresh_web_btn)
        web_control_layout.addStretch()

        left_layout.addLayout(web_control_layout, 0)

        # Đặt nội dung trái vào khung bo góc
        left_panel_layout.addWidget(left_content)

        # Thêm khung bo góc vào splitter (thay vì add trực tiếp left_widget)
        self.main_splitter.addWidget(left_panel)

        # ========== BÊN PHẢI: TẠO KHUNG BO GÓC + TIÊU ĐỀ TRONG BORDER ==========
        right_panel = QFrame()
        right_panel.setObjectName("rightPanel")
        right_panel.setAttribute(Qt.WA_StyledBackground, True)  # để nền vẽ theo stylesheet
        right_panel.setStyleSheet("""
            #rightPanel {
                background-color: #1f1f1f;
                border: 2px solid #444444;
                border-radius: 12px;
            }
        """)
        right_panel_layout = QVBoxLayout(right_panel)
        right_panel_layout.setContentsMargins(12, 12, 12, 12)  # chừa khoảng để hiện góc bo
        right_panel_layout.setSpacing(10)

        # Nội dung bên trong khung phải
        right_content = QWidget()
        right_layout = QVBoxLayout(right_content)
        right_layout.setContentsMargins(5, 5, 5, 5)
        right_layout.setSpacing(10)

        # Tiêu đề trong border (giống bên trái)
        processed_video_label = QLabel("Video đã xử lý")
        processed_video_label.setStyleSheet("""
            QLabel {
                color: #00bcd4;
                font-size: 16px;
                font-weight: bold;
                margin-bottom: 5px;
            }
        """)
        right_layout.addWidget(processed_video_label)

        # Video display cho kết quả xử lý
        self.processed_video_display = VideoDisplay()
        self.processed_video_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_layout.addWidget(self.processed_video_display, 2)

        # Bảng điều khiển
        control_panel = ModernGroupBox("Điều khiển & Cài đặt")
        control_layout = QGridLayout(control_panel)
        control_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        control_layout.addWidget(QLabel("Scale Factor:"), 0, 0)
        self.scale_slider = QSlider(Qt.Horizontal)
        self.scale_slider.setRange(10, 100)
        self.scale_slider.setValue(50)
        self.scale_slider.valueChanged.connect(self.update_scale_factor)
        self.scale_label = QLabel("0.5")
        control_layout.addWidget(self.scale_slider, 0, 1)
        control_layout.addWidget(self.scale_label, 0, 2)

        control_layout.addWidget(QLabel("Processing FPS:"), 1, 0)
        self.fps_spinbox = QSpinBox()
        self.fps_spinbox.setRange(1, 60)
        self.fps_spinbox.setValue(30)
        self.fps_spinbox.valueChanged.connect(self.update_processing_fps)
        control_layout.addWidget(self.fps_spinbox, 1, 1)

        self.show_stats_checkbox = QCheckBox("Hiển thị Thống kê")
        self.show_stats_checkbox.setChecked(True)
        self.show_stats_checkbox.stateChanged.connect(self.toggle_stats_display)
        control_layout.addWidget(self.show_stats_checkbox, 1, 2)

        control_layout.addWidget(QLabel("Điều khiển Video:"), 2, 0)
        button_layout = QHBoxLayout()
        self.start_btn = ModernButton("Bắt đầu", "#4CAF50")
        self.start_btn.clicked.connect(self.start_processing)
        self.stop_btn = ModernButton("Dừng", "#f44336")
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)

        button_layout.addWidget(self.start_btn)
        button_layout.addWidget(self.stop_btn)
        control_layout.addLayout(button_layout, 2, 1, 1, 2)
        right_layout.addWidget(control_panel, 0)

        # === Chế độ xử lý (NEW) ===
        processing_mode_panel = ModernGroupBox("Chế độ xử lý")
        pm_layout = QGridLayout(processing_mode_panel)
        pm_layout.setHorizontalSpacing(10)
        pm_layout.setVerticalSpacing(8)

        pm_layout.setColumnStretch(0, 0)
        pm_layout.setColumnStretch(1, 1)
        pm_layout.setColumnStretch(2, 0)
        pm_layout.setColumnStretch(3, 1)

        # Hàng 0: Chế độ (2 checkbox trên cùng 1 dòng)
        mode_label = QLabel("Chế độ:")
        pm_layout.addWidget(mode_label, 0, 0)

        # Frame chứa checkboxes để dễ quản lý layout
        checkbox_frame = QFrame()
        checkbox_layout = QHBoxLayout(checkbox_frame)
        checkbox_layout.setContentsMargins(0, 0, 0, 0)
        checkbox_layout.setSpacing(20)

        # Backend chọn
        # pm_layout.addWidget(QLabel("Backend:"), 0, 0)
        self.opencv_checkbox = QCheckBox("OpenCV")
        self.yolo_checkbox = QCheckBox("YOLOv8")
        self.opencv_checkbox.toggled.connect(self.on_backend_checkbox_toggled)
        self.yolo_checkbox.toggled.connect(self.on_backend_checkbox_toggled)

        checkbox_layout.addWidget(self.opencv_checkbox)
        checkbox_layout.addWidget(self.yolo_checkbox)
        checkbox_layout.addStretch(1)

        pm_layout.addWidget(checkbox_frame, 0, 1, 1, 3)

        # Hàng 1: Weights (text + nút Chọn...)
        pm_layout.addWidget(QLabel("Weights:"), 1, 0)
        self.weights_edit = QTextEdit()
        self.weights_edit.setFixedHeight(28)
        self.weights_edit.setText("yolov8n.pt")
        self.weights_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        pm_layout.addWidget(self.weights_edit, 1, 1, 1, 2)

        self.browse_weights_btn = ModernButton("Chọn...", "#607D8B")
        self.browse_weights_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.browse_weights_btn.clicked.connect(self.on_browse_weights)
        pm_layout.addWidget(self.browse_weights_btn, 1, 3)

        # Hàng 2: Thiết bị và Đối tượng trên cùng 1 dòng
        pm_layout.addWidget(QLabel("Thiết bị:"), 2, 0)
        self.device_combo = QComboBox()
        device_items = ["cpu"]
        try:
            if (torch is not None) and torch.cuda.is_available():
                device_items.insert(0, "0")  # GPU0
        except Exception:
            pass
        self.device_combo.addItems(device_items)
        self.device_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        pm_layout.addWidget(self.device_combo, 2, 1)

        pm_layout.addWidget(QLabel("Đối tượng:"), 2, 2)
        self.class_combo = QComboBox()
        self.class_combo.addItem("Tất cả")
        self.class_combo.currentIndexChanged.connect(self.on_selected_class_changed)
        self.class_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        pm_layout.addWidget(self.class_combo, 2, 3)

        right_layout.addWidget(processing_mode_panel, 0)

        # === Nhận diện - Độ chính xác (NEW) ===
        detection_panel = ModernGroupBox("Nhận diện - Độ chính xác")
        det_layout = QGridLayout(detection_panel)
        det_layout.addWidget(QLabel("Ngưỡng độ chính xác:"), 0, 0)

        self.det_slider = QSlider(Qt.Horizontal)
        self.det_slider.setRange(0, 100)
        self.det_slider.setValue(int(self.detection_threshold * 100))  # 50 -> 0.50
        self.det_slider.valueChanged.connect(self.update_detection_threshold)
        self.det_label = QLabel(f"{self.detection_threshold:.2f}")

        det_layout.addWidget(self.det_slider, 0, 1)
        det_layout.addWidget(self.det_label, 0, 2)

        right_layout.addWidget(detection_panel, 0)  # Fixed height group box

        # Bảng thống kê
        self.stats_panel = ModernGroupBox("Thống kê Hiệu suất")
        self.stats_layout = QVBoxLayout(self.stats_panel)

        self.stats_table = StatsTable()
        self.stats_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stats_layout.addWidget(self.stats_table, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #444444;
                border-radius: 4px;
                text-align: center;
                background-color: #2a2a2a;
                color: white;
            }
            QProgressBar::chunk {
                background-color: #00bcd4;
                border-radius: 2px;
            }
        """)
        self.progress_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.stats_layout.addWidget(self.progress_bar, 0)

        right_layout.addWidget(self.stats_panel, 1)

        # === Kết quả phân tích (NEW) ===
        self.analysis_panel = ModernGroupBox("Kết quả phân tích")
        analysis_layout = QVBoxLayout(self.analysis_panel)

        self.analysis_text = QTextEdit()
        self.analysis_text.setReadOnly(True)
        self.analysis_text.setFixedHeight(130)  # cao vừa phải
        self.analysis_text.setStyleSheet("""
            QTextEdit {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 6px;
                color: #e0e0e0;
                font-family: Consolas, 'Courier New', monospace;
                font-size: 12px;
                padding: 6px;
            }
        """)
        analysis_layout.addWidget(self.analysis_text)
        right_layout.addWidget(self.analysis_panel, 0)

        # === Kết quả phân tích (NEW) ===

        # Gắn nội dung vào khung bo góc và thêm vào splitter
        right_panel_layout.addWidget(right_content)
        self.main_splitter.addWidget(right_panel)

        # Đặt định hướng phân bổ 7:3
        self.main_splitter.setStretchFactor(0, 8)
        self.main_splitter.setStretchFactor(1, 2)

        # Đặt tỉ lệ chính xác 70% : 30% sau khi layout xong
        QTimer.singleShot(0, lambda: self.apply_splitter_ratio(0.8))

    def apply_splitter_ratio(self, left_ratio=0.8):
        """Đặt tỉ lệ splitter theo phần trăm chiều rộng"""
        total = self.main_splitter.size().width()
        if total <= 0:
            # fallback khi gọi quá sớm
            total = self.width()
        left = int(total * left_ratio)
        right = max(1, total - left)
        self.main_splitter.setSizes([left, right])

    # NEW: cập nhật ngưỡng độ chính xác từ slider
    def update_detection_threshold(self, value):
        self.detection_threshold = round(value / 100.0, 2)
        if hasattr(self, "det_label"):
            self.det_label.setText(f"{self.detection_threshold:.2f}")
        # NEW: nếu YOLO đang dùng, set conf
        if hasattr(self, "video_thread"):
            self.video_thread.set_confidence_threshold(self.detection_threshold)

    # NEW: Cập nhật kết quả phân tích (giả lập dựa trên độ sáng trung bình)
    def update_analysis_results(self, frame):
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_intensity = float(np.mean(gray))
            score = mean_intensity / 255.0  # điểm "tự tin" giả lập 0..1
            pass_fail = "Đạt" if score >= self.detection_threshold else "Không đạt"
            now_str = datetime.now().strftime("%H:%M:%S")
            text = (
                f"Thời gian: {now_str}\n"
                f"Ngưỡng độ chính xác (threshold): {self.detection_threshold:.2f}\n"
                f"Điểm đánh giá (giả lập): {score:.2f}\n"
                f"Kết luận: {pass_fail}\n"
                f"Kích thước khung xử lý: {frame.shape[1]}x{frame.shape[0]}\n"
            )
            self.analysis_text.setPlainText(text)
        except Exception as e:
            self.analysis_text.setPlainText(f"Lỗi phân tích: {e}")

    def apply_backend_from_checkboxes(self):
        """Đọc trạng thái 2 checkbox và áp dụng backend + enable/disable control"""
        backend = 'yolov8' if self.yolo_checkbox.isChecked() else 'opencv'
        self.video_thread.set_backend(backend)
        self.current_backend = backend

        is_yolo = (backend == 'yolov8')
        self.weights_edit.setEnabled(is_yolo)
        self.browse_weights_btn.setEnabled(is_yolo)
        self.device_combo.setEnabled(is_yolo)
        self.class_combo.setEnabled(is_yolo)

        # Cập nhật tiêu đề hiển thị video
        self.update_processed_video_title(backend)

        # Gửi device/weights ngay nếu là YOLO
        if is_yolo:
            self.video_thread.set_yolo_weights(self.weights_edit.toPlainText().strip())
            self.video_thread.set_yolo_device(self.device_combo.currentText().strip())

    def update_processed_video_title(self, backend):
        """Cập nhật tiêu đề khung video bên phải theo backend"""
        if hasattr(self, 'processed_video_title_label'):
            if backend == 'opencv':
                self.processed_video_title_label.setText("Video đã xử lý - OpenCV Effects")
            else:
                self.processed_video_title_label.setText("Video đã xử lý - YOLOv8 Object Detection")

    def on_backend_checkbox_toggled(self):
        """Đảm bảo chỉ 1 checkbox được chọn và áp dụng backend"""
        sender = self.sender()

        # Đảm bảo độc quyền: nếu một cái được check -> cái kia phải uncheck
        if sender == self.opencv_checkbox and self.opencv_checkbox.isChecked():
            self.yolo_checkbox.blockSignals(True)
            self.yolo_checkbox.setChecked(False)
            self.yolo_checkbox.blockSignals(False)
        elif sender == self.yolo_checkbox and self.yolo_checkbox.isChecked():
            self.opencv_checkbox.blockSignals(True)
            self.opencv_checkbox.setChecked(False)
            self.opencv_checkbox.blockSignals(False)
        # Nếu cả 2 đều đang uncheck (user click hủy) -> giữ lại OpenCV làm mặc định
        if not self.opencv_checkbox.isChecked() and not self.yolo_checkbox.isChecked():
            self.opencv_checkbox.blockSignals(True)
            self.opencv_checkbox.setChecked(True)
            self.opencv_checkbox.blockSignals(False)

        # Áp dụng cấu hình theo checkbox
        self.apply_backend_from_checkboxes()

    def on_browse_weights(self):
        path, _ = QFileDialog.getOpenFileName(self, "Chọn file weights YOLO", "", "Model (*.pt *.onnx *.engine *.tflite);;Tất cả (*)")
        if path:
            self.weights_edit.setText(path)
            self.video_thread.set_yolo_weights(path)

    def on_yolo_ready(self, names: list):
        """Nhận danh sách lớp từ thread khi model đã sẵn sàng"""
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for n in names:
            self.class_combo.addItem(n)
        self.class_combo.blockSignals(False)

    def on_selected_class_changed(self, idx):
        name = self.class_combo.currentText()
        self.video_thread.set_selected_class_by_name(name)

        
    def setup_styling(self):
        """Thiết lập styling chung cho ứng dụng"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
                color: white;
            }
            QWidget {
                background-color: transparent;
            }
            QLabel {
                color: white;
            }
            QSlider::groove:horizontal {
                border: 1px solid #444444;
                height: 6px;
                background: #2a2a2a;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #00bcd4;
                border: 1px solid #00bcd4;
                width: 18px;
                margin: -2px 0;
                border-radius: 9px;
            }
            QSlider::sub-page:horizontal {
                background: #00bcd4;
                border-radius: 3px;
            }
            QSpinBox {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 4px;
                color: white;
            }
            QSpinBox:focus {
                border-color: #00bcd4;
            }
            QCheckBox {
                color: white;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 2px;
                border: 1px solid #444444;
                background-color: #2a2a2a;
            }
            QCheckBox::indicator:checked {
                background-color: #00bcd4;
                border-color: #00bcd4;
            }
        """)
        
    def setup_video_processing(self):
        """Thiết lập xử lý video"""
        self.video_thread = VideoProcessingThread()
        self.video_thread.frame_processed.connect(self.update_processed_video)
        self.video_thread.stats_updated.connect(self.update_stats)
        self.video_thread.yolo_ready.connect(self.on_yolo_ready)
        
    def setup_timers(self):
        """Thiết lập timers"""
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_ui)
        self.update_timer.start(100)  # Update UI mỗi 100ms
        
    def load_web_video(self):
        """Tải video từ web"""
        url = "https://322722.com/game/sg/01#/"
        # Quan trọng: QWebEngineView.load yêu cầu QUrl, không phải str
        try:
            from PySide6.QtCore import QUrl
            self.web_view.setUrl(QUrl(url))
        except Exception:
            # Fallback
            try:
                self.web_view.load(QUrl(url))
            except Exception as _load_err:
                print(f"⚠️ Không thể tải URL '{url}': {_load_err}")

    def start_processing(self):
        # Đồng bộ tham số chung
        self.video_thread.set_scale_factor(self.scale_slider.value() / 100.0)
        self.video_thread.set_processing_fps(self.fps_spinbox.value())

        # Áp dụng backend từ checkbox (đã tự set trong on_backend_checkbox_toggled, nhưng gọi lại để chắc chắn)
        self.apply_backend_from_checkboxes()

        # Đồng bộ selected class
        self.on_selected_class_changed(self.class_combo.currentIndex())

        # Đồng bộ conf (ngưỡng)
        self.video_thread.set_confidence_threshold(self.detection_threshold)

        # Khởi chạy thread
        if not self.video_thread.isRunning():
            self.video_thread.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def stop_processing(self):
        """Dừng xử lý video"""
        self.video_thread.stop()
        self.video_thread.wait()
        
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        
    def update_scale_factor(self, value):
        """Cập nhật scale factor"""
        self.scale_label.setText(f"{value/100:.2f}")
        
    def update_processing_fps(self, value):
        """Cập nhật processing FPS"""
        pass

    def toggle_stats_display(self, state):
        """Toggle hiển thị thống kê"""
        # SỬA LẠI: Sử dụng setVisible thay vì kiểm tra state
        is_visible = self.show_stats_checkbox.isChecked()
        self.stats_panel.setVisible(is_visible)

    def update_processed_video(self, frame):
        """Cập nhật video đã xử lý"""
        self.processed_video_display.update_frame(frame)

    def update_stats(self, stats):
        self.stats_table.update_stats(stats)

        # Progress bar (giả lập)
        current_frame = stats.get('frame_count', 0)
        total_frames = 1000
        progress = min(100, (current_frame % total_frames) / total_frames * 100)
        self.progress_bar.setValue(int(progress))

        # NEW: phân tích theo backend & stats
        self.update_analysis_from_stats(stats)

    def update_analysis_from_stats(self, stats: dict):
        backend = stats.get('backend', 'opencv')
        now_str = datetime.now().strftime("%H:%M:%S")

        if backend == 'yolov8':
            selected_class = stats.get('selected_class', 'Tất cả')
            total = stats.get('detections_total', 0)
            selected_count = stats.get('selected_class_count', 0)
            detected_classes = stats.get('detected_classes', '—')
            conf = stats.get('yolo_conf', self.detection_threshold)

            # Điều kiện đạt:
            # - Nếu chọn 'Tất cả': có >=1 detection
            # - Nếu chọn 1 lớp: có >=1 detection của lớp đó
            if selected_class == 'Tất cả':
                pass_fail = "Đạt" if total > 0 else "Không đạt"
            else:
                pass_fail = "Đạt" if selected_count > 0 else "Không đạt"

            text = (
                f"Thời gian: {now_str}\n"
                f"Backend: YOLOv8\n"
                f"Conf (ngưỡng): {conf:.2f}\n"
                f"Đối tượng theo dõi: {selected_class}\n"
                f"Tổng phát hiện: {total}\n"
                f"Số lượng theo dõi: {selected_count}\n"
                f"Các lớp phát hiện: {detected_classes}\n"
                f"Kết luận: {pass_fail}\n"
            )
            self.analysis_text.setPlainText(text)
        else:
            # OpenCV: giữ logic giả lập độ sáng
            self.analysis_text.setPlainText(
                f"Thời gian: {now_str}\n"
                f"Backend: OpenCV (giả lập)\n"
                f"Ngưỡng độ chính xác (threshold): {self.detection_threshold:.2f}\n"
                f"Gợi ý: Chuyển sang YOLOv8 để sử dụng nhận diện vật thể thật.\n"
            )

    def update_ui(self):
        """Cập nhật UI"""
        # Cập nhật thời gian hiện tại
        current_time = datetime.now().strftime("%H:%M:%S")
        if hasattr(self, 'time_label'):
            self.time_label.setText(f"Thời gian: {current_time}")
        
    def closeEvent(self, event):
        """Xử lý khi đóng ứng dụng"""
        self.video_thread.stop()
        self.video_thread.wait()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Thiết lập font cho ứng dụng
    font = QFont("Arial", 10)
    app.setFont(font)

    # Thiết lập biểu tượng ứng dụng (Application-level) để hiển thị trên taskbar Windows
    try:
        app_icon_path = Functions.set_svg_icon("logo.ico") or Functions.set_svg_icon("logo.png")
        if app_icon_path:
            app.setWindowIcon(QIcon(app_icon_path))
    except Exception:
        pass
    
    # Tạo và hiển thị ứng dụng
    window = VideoProcessingApp()
    try:
        win_icon_path = Functions.set_svg_icon("logo.ico") or Functions.set_svg_icon("logo.png")
        if win_icon_path:
            window.setWindowIcon(QIcon(win_icon_path))
    except Exception:
        pass
    window.show()
    
    # Tải video web mặc định
    window.load_web_video()
    
    sys.exit(app.exec())