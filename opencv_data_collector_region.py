#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import os
import cv2
import numpy as np
import threading
import time
import json
import pickle
import hashlib
import queue
import logging
from datetime import datetime
from pathlib import Path
from gui.core.functions import Functions
from gui.widgets.py_spin_box import PySpinBox
from gui.widgets.py_check_box import PyCheckBox
from gui.widgets.py_combo_box import PyComboBox
from gui.widgets.py_slider import PySlider
from gui.widgets.py_push_button import PyPushButton
from gui.widgets.py_radio_toggle import PyRadioToggle
from gui.widgets.py_icon_button import PyIconButton
from gui.widgets.py_line_edit import PyLineEdit
from gui.widgets.py_splitter import PySplitter
from collections import defaultdict, deque

# Optional import for psutil (may not be available in all environments)
# from region_selector import RegionSelector
try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
import requests
from urllib.parse import urlparse
from qt_core import *
from gui.core.functions import Functions
from gui.core.functions import Functions
from PySide6.QtWebEngineWidgets import QWebEngineView
from ultralytics import YOLO
try:
    import torch
except Exception:
    torch = None
from PySide6.QtWebEngineCore import QWebEngineSettings

# Import các module cần thiết
PYAUTOGUI_AVAILABLE = False
try:
    import os

    # Kiểm tra xem có display environment không
    if os.environ.get('DISPLAY') or os.name == 'nt':
        import pyautogui

        PYAUTOGUI_AVAILABLE = True
    else:
        print("Warning: No DISPLAY environment - screen capture limited")
except ImportError:
    PYAUTOGUI_AVAILABLE = False
    print("Warning: pyautogui not available - screen capture limited")
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Import YOLO for video processing
try:
    from ultralytics import YOLO

    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: YOLOv8 not available - video processing features limited")

# Custom SSL context
import ssl


def create_bypass_ssl_context():
    """Tạo SSL context bypass cho testing"""
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx

# --- Ensure UTF-8 logging/console on Windows to avoid UnicodeEncodeError ---
import io

def _ensure_utf8_logging():
    try:
        # Force Python UTF-8 mode if possible
        os.environ.setdefault("PYTHONUTF8", "1")

        # Reconfigure stdout/stderr to UTF-8 to print emoji/Vietnamese chars
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        else:
            try:
                sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
            except Exception:
                pass
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        else:
            try:
                sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
            except Exception:
                pass

        # Reset logging handlers to use UTF-8
        try:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s %(levelname)s: %(message)s",
                handlers=[
                    logging.StreamHandler(sys.stdout),
                    logging.FileHandler("log.txt", encoding="utf-8"),
                ],
                force=True,
            )
        except Exception:
            pass
    except Exception:
        # Best-effort; continue even if configuration fails
        pass

_ensure_utf8_logging()


# Monkey patch requests for testing
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.ssl_ import create_urllib3_context


class SSLBypassAdapter(HTTPAdapter):
    """HTTP Adapter với SSL bypass"""

    def init_poolmanager(self, *args, **kwargs):
        kwargs['ssl_context'] = create_bypass_ssl_context()
        return super().init_poolmanager(*args, **kwargs)


# Apply SSL bypass globally
session = requests.Session()
session.mount('https://', SSLBypassAdapter())

# Configure logging for video processing
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('video_processing.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def get_model_path(model_filename='best.pt'):
    """
    Lấy đường dẫn đúng đến model file, tương thích với cả script và exe.
    
    Args:
        model_filename: Tên file model (mặc định: 'best.pt' hoặc đường dẫn tương đối)
    
    Returns:
        Đường dẫn tuyệt đối đến model file
    """
    try:
        frozen = getattr(sys, 'frozen', False)
        # Base khi chạy script hoặc exe
        base_path = Path(sys.executable).parent if frozen else Path(__file__).parent
        # Khi đóng gói PyInstaller, tài nguyên có thể nằm trong sys._MEIPASS
        meipass_path = Path(getattr(sys, '_MEIPASS', base_path)) if frozen else None

        mf = Path(model_filename)

        # Tập hợp các vị trí có thể chứa model
        candidates = []

        # Nếu truyền đường dẫn dạng 'resources/yolov8/best.pt', thử nguyên mẫu này trước
        candidates.append(base_path / mf)
        candidates.append(base_path.parent / mf)
        if meipass_path:
            candidates.append(meipass_path / mf)

        # Thử theo tên file ở các thư mục phổ biến
        name_only = mf.name
        common_dirs = [
            base_path,
            base_path / 'models',
            base_path.parent,
            base_path / 'resources' / 'yolov8',
            base_path.parent / 'resources' / 'yolov8',
        ]
        if meipass_path:
            common_dirs += [
                meipass_path,
                meipass_path / 'models',
                meipass_path / 'resources' / 'yolov8',
            ]

        for d in common_dirs:
            candidates.append(d / name_only)

        # Trả về đường dẫn đầu tiên tồn tại
        for p in candidates:
            try:
                if p.exists():
                    logger.info(f"🔎 Model file resolved: {p}")
                    return str(p.absolute())
            except Exception:
                # Bỏ qua lỗi kiểm tra tồn tại từng ứng viên
                pass

        # Fallback: trả về đường dẫn tại base_path để YOLO báo lỗi rõ ràng nếu không tồn tại
        fallback_path = base_path / name_only
        logger.warning(f"⚠️ Model file not found, using fallback path: {fallback_path}")
        return str(fallback_path.absolute())

    except Exception as e:
        logger.error(f"❌ Error getting model path: {e}")
        # Fallback về tên file gốc
        return model_filename


class AsyncVideoProcessor:
    """Xử lý video bất đồng bộ để tránh treo UI"""

    def __init__(self, model_path='best.pt', confidence=0.8, enable_recognition_visualization=False):
        # Sử dụng get_model_path để lấy đường dẫn đúng (tương thích với exe)
        if model_path == 'best.pt' or not os.path.isabs(model_path):
            self.model_path = get_model_path(model_path)
        else:
            self.model_path = model_path
        self.confidence = confidence
        self.enable_recognition_visualization = enable_recognition_visualization
        self.model = None
        self.processing = False
        self.progress_callback = None
        self.result_callback = None
        self.error_callback = None
        self.logger = logging.getLogger(f"{__name__}.AsyncVideoProcessor")
        
    def load_model(self):
        """Tải model YOLO một cách an toàn"""
        try:
            if not YOLO_AVAILABLE:
                self.logger.error("YOLO not available - video processing features limited")
                return False
            
            # Kiểm tra file tồn tại trước khi load
            if not os.path.exists(self.model_path):
                error_msg = f"Model file not found: {self.model_path}"
                self.logger.error(error_msg)
                if self.error_callback:
                    self.error_callback(error_msg)
                return False
            
            # Load model với error handling tốt hơn
            try:
                self.model = YOLO(self.model_path)
                # Chọn thiết bị ưu tiên: GPU nếu sẵn sàng, ngược lại CPU
                if (torch is not None) and hasattr(torch, 'cuda') and torch.cuda.is_available():
                    self._yolo_device_preferred = '0'  # GPU 0
                    self.logger.info("🔌 YOLO preferred device: GPU (0)")
                else:
                    self._yolo_device_preferred = 'cpu'
                    self.logger.info("🔌 YOLO preferred device: CPU")
                self.logger.info(f"✅ YOLO model loaded successfully: {self.model_path}")
                return True
            except Exception as load_error:
                error_msg = f"Failed to load YOLO model from {self.model_path}: {load_error}"
                self.logger.error(error_msg)
                import traceback
                self.logger.error(traceback.format_exc())
                if self.error_callback:
                    self.error_callback(error_msg)
                return False
        except Exception as e:
            error_msg = f"Unexpected error loading model: {e}"
            self.logger.error(error_msg)
            import traceback
            self.logger.error(traceback.format_exc())
            if self.error_callback:
                self.error_callback(error_msg)
            return False

    def set_callbacks(self, progress_callback=None, result_callback=None, error_callback=None):
        """Thiết lập callback functions"""
        self.progress_callback = progress_callback
        self.result_callback = result_callback
        self.error_callback = error_callback

    def process_video_async(self, video_path, output_dir):
        """Xử lý video trong thread riêng"""
        self.logger.info(f"Starting async video processing: {video_path}")

        if not self.model:
            if not self.load_model():
                error_msg = "Failed to load YOLO model"
                self.logger.error(error_msg)
                if self.error_callback:
                    self.error_callback(error_msg)
                return

        thread = threading.Thread(target=self._process_video_thread, args=(video_path, output_dir))
        thread.daemon = True
        thread.start()
        self.logger.info("Video processing thread started")

    def _process_video_thread(self, video_path, output_dir):
        """Thread xử lý video chính"""
        try:
            self.processing = True
            self.logger.info(f"Starting video processing thread: {video_path}")

            splitter = SmartVideoSplitter(self.model, self.confidence, self.enable_recognition_visualization)

            if self.progress_callback:
                splitter.set_progress_callback(self.progress_callback)

            result = splitter.split_video(video_path, output_dir)

            self.logger.info(f"Video processing completed successfully: {result.get('total_matches', 0)} matches found")

            if self.result_callback:
                self.result_callback(result)

        except Exception as e:
            error_msg = f"Video processing error: {str(e)}"
            self.logger.error(error_msg)
            if self.error_callback:
                self.error_callback(error_msg)
        finally:
            self.processing = False
            self.logger.info("Video processing thread finished")


class SmartVideoSplitter:
    """Tách video thông minh dựa trên YOLO detection với decision structure"""

    def __init__(self, model, confidence=0.8, enable_recognition_visualization=False):
        self.model = model
        self.confidence = confidence
        self.enable_recognition_visualization = enable_recognition_visualization
        self.progress_callback = None
        self.frame_skip = 3  # Xử lý mỗi 3 frame để tăng tốc độ
        self.logger = logging.getLogger(f"{__name__}.SmartVideoSplitter")

        # Performance optimization settings for large videos
        self.max_memory_frames = 1000  # Maximum frames to keep in memory
        self.batch_size = 50  # Process frames in batches
        self.temp_dir = None  # Temporary directory for large video processing

    def set_progress_callback(self, callback):
        """Thiết lập progress callback"""
        self.progress_callback = callback

    def _update_progress(self, current, total, message=""):
        """Cập nhật tiến độ xử lý"""
        if self.progress_callback:
            progress = int((current / total) * 100)
            self.progress_callback(progress, message)

    def split_video(self, video_path, output_dir):
        """
        Tách video tự động dựa trên phát hiện:
        - Tự động split khi phát hiện "End"
        - Tự động phân loại bluewin và redwin
        """
        self.logger.info(f"Starting smart video splitting: {video_path}")

        # Create a temporary directory for large video processing
        self.temp_dir = os.path.join(output_dir, 'temp_processing')
        os.makedirs(self.temp_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            error_msg = f"Cannot open video: {video_path}"
            self.logger.error(error_msg)
            raise Exception(error_msg)

        # Lấy thông tin video
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.logger.info(f"Video info: {total_frames} frames, {fps} FPS, {frame_width}x{frame_height}")

        if total_frames == 0:
            self.logger.warning("Video has 0 frames - processing aborted")
            cap.release()
            return {'total_matches': 0, 'output_directory': output_dir, 'video_path': video_path, 'total_frames': 0,
                    'processed_frames': 0}

        # Các thư mục đầu ra
        output_dirs = {
            'blue_win': os.path.join(output_dir, 'blue_win'),
            'red_win': os.path.join(output_dir, 'red_win'),
            'unknown': os.path.join(output_dir, 'unknown')
        }

        for dir_path in output_dirs.values():
            os.makedirs(dir_path, exist_ok=True)

        # Biến theo dõi trạng thái
        current_match_frames = []
        match_started = False
        match_count = 0
        processed_frames = 0

        # Các biến phát hiện thông minh
        consecutive_blue_wins = 0
        consecutive_red_wins = 0
        win_confirmation_frames = 5  # Cần 5 frame liên tiếp để xác nhận

        frame_batch = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_batch.append(frame)

            # Process batch when it's full or at the end of the video
            if len(frame_batch) >= self.batch_size:
                self._process_frame_batch(frame_batch, fps, frame_width, frame_height, output_dirs, match_started,
                                          current_match_frames, consecutive_blue_wins, consecutive_red_wins,
                                          win_confirmation_frames, match_count, self.enable_recognition_visualization)
                frame_batch = []  # Clear the batch

            processed_frames += 1

            # Cập nhật tiến độ
            if processed_frames % 30 == 0:  # Cập nhật mỗi 30 frame
                self._update_progress(processed_frames, total_frames,
                                      f"Processing frame {processed_frames}/{total_frames}")

        # Process any remaining frames
        if frame_batch:
            self._process_frame_batch(frame_batch, fps, frame_width, frame_height, output_dirs, match_started,
                                      current_match_frames, consecutive_blue_wins, consecutive_red_wins,
                                      win_confirmation_frames, match_count, self.enable_recognition_visualization)

        # Lưu match cuối cùng nếu còn
        if current_match_frames:
            final_decision = {
                "bluewin": consecutive_blue_wins >= win_confirmation_frames,
                "redwin": consecutive_red_wins >= win_confirmation_frames,
                "end": True  # Giả định match kết thúc ở cuối video
            }

            self._save_match_segment(
                current_match_frames,
                final_decision,
                fps,
                frame_width,
                frame_height,
                output_dirs
            )
            match_count += 1
            print(f"✅ Final match {match_count} saved: {final_decision}")

        cap.release()

        # Kết quả xử lý
        result = {
            'total_matches': match_count,
            'output_directory': output_dir,
            'video_path': video_path,
            'total_frames': total_frames,
            'processed_frames': processed_frames
        }

        self._update_progress(total_frames, total_frames, "Processing complete!")
        print(f"🎉 Video processing complete: {match_count} matches saved")

        # Clean up the temporary directory
        if self.temp_dir and os.path.exists(self.temp_dir):
            import shutil
            shutil.rmtree(self.temp_dir)
            self.logger.info(f"Temporary directory cleaned up: {self.temp_dir}")

        return result

    def _process_frame_batch(self, frame_batch, fps, frame_width, frame_height, output_dirs, match_started,
                             current_match_frames, consecutive_blue_wins, consecutive_red_wins, win_confirmation_frames,
                             match_count, enable_recognition_visualization=False):
        for frame in frame_batch:
            if len(current_match_frames) > self.max_memory_frames:
                # Offload frames to temporary storage to save memory
                temp_frame_path = os.path.join(self.temp_dir, f"frame_{len(current_match_frames)}.jpg")
                cv2.imwrite(temp_frame_path, frame)
                current_match_frames.append(temp_frame_path)
            else:
                current_match_frames.append(frame)

            # Analyze frame
            decision = self._analyze_frame(frame)

            if decision["start"] and not match_started:
                match_started = True
                current_match_frames = [frame]
                consecutive_blue_wins = 0
                consecutive_red_wins = 0
                self.logger.info("Match started")

            elif match_started:
                # Logic for handling match frames, wins, and saving segments
                if decision["bluewin"]:
                    consecutive_blue_wins += 1
                    consecutive_red_wins = 0
                elif decision["redwin"]:
                    consecutive_red_wins += 1
                    consecutive_blue_wins = 0
                else:
                    consecutive_blue_wins = 0
                    consecutive_red_wins = 0

                if decision[
                    "end"] or consecutive_blue_wins >= win_confirmation_frames or consecutive_red_wins >= win_confirmation_frames:
                    final_decision = {
                        "bluewin": consecutive_blue_wins >= win_confirmation_frames,
                        "redwin": consecutive_red_wins >= win_confirmation_frames,
                        "end": decision["end"]
                    }

                    self._save_match_segment(
                        current_match_frames,
                        final_decision,
                        fps,
                        frame_width,
                        frame_height,
                        output_dirs
                    )

                    match_count += 1
                    match_started = False
                    current_match_frames = []
                    consecutive_blue_wins = 0
                    consecutive_red_wins = 0
                    self.logger.info(f"Match {match_count} saved: {final_decision}")

    def _analyze_frame(self, frame):
        """
        Phân tích frame với YOLO và trả về decision structure
        """
        decision = {
            "bluewin": False,
            "redwin": False,
            "start": False,
            "end": False
        }

        try:
            # Thực hiện detection
            results = self.model(frame, conf=self.confidence)

            for result in results:
                boxes = result.boxes.xyxy.tolist()
                classes = result.boxes.cls.tolist()
                names = result.names
                confidences = result.boxes.conf.tolist()

                for box, cls, conf in zip(boxes, classes, confidences):
                    name = names[int(cls)].lower()

                    # Phát hiện các class cần thiết
                    if name == "bluewin":
                        decision["bluewin"] = True
                    elif name == "redwin":
                        decision["redwin"] = True
                    elif name == "start":
                        decision["start"] = True
                    elif name == "end":
                        decision["end"] = True

        except Exception as e:
            print(f"Warning: Frame analysis error: {e}")

        return decision

    def _save_match_segment(self, frames, decision, fps, width, height, output_dirs):
        """Lưu đoạn video match đã phát hiện"""
        if not frames:
            return

        # Determine output directory
        if decision["bluewin"]:
            match_result = "blue_win"
        elif decision["redwin"]:
            match_result = "red_win"
        else:
            # NEW: Use "Khong xac dinh" for Vietnamese consistency
            # Check if the Vietnamese folder exists, otherwise use "unknown"
            khong_xac_dinh_path = output_dirs.get('khong_xac_dinh',
                                                  os.path.join(os.path.dirname(output_dirs.get('unknown', '')),
                                                               'Khong xac dinh'))
            match_result = "Khong xac dinh" if os.path.exists(khong_xac_dinh_path) else "unknown"

        output_folder = output_dirs[match_result]

        # Create a unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        video_filename = f"match_{timestamp}.mp4"
        video_filepath = os.path.join(output_folder, video_filename)

        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_filepath, fourcc, fps, (width, height))

        # Write frames to video
        for frame_data in frames:
            if isinstance(frame_data, str):
                # Frame is a path to an image on disk
                frame = cv2.imread(frame_data)
                if frame is not None:
                    out.write(frame)
                else:
                    self.logger.warning(f"Could not read frame from {frame_data}")
            else:
                # Frame is in memory
                out.write(frame_data)

        out.release()
        self.logger.info(f"Saved match segment to {video_filepath}")

        # Xác định thư mục đầu ra dựa trên decision
        if decision["bluewin"]:
            output_path = output_dirs['blue_win']
            match_type = "blue_win"
        elif decision["redwin"]:
            output_path = output_dirs['red_win']
            match_type = "red_win"
        else:
            output_path = output_dirs['unknown']
            match_type = "unknown"

        # Tạo tên file với timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        video_filename = os.path.join(output_path, f"match_{match_type}_{timestamp}.mp4")

        try:
            # Tạo video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_filename, fourcc, fps, (width, height))

            # Ghi các frame
            for frame in frames:
                out.write(frame)

            out.release()
            print(f"💾 Saved: {video_filename} ({len(frames)} frames)")

        except Exception as e:
            print(f"❌ Failed to save video segment: {e}")


class DataCollectionWorker(QThread):
    """Thread worker chính cho việc thu thập dữ liệu - MỞ RỘNG HỖ TRỢ WEB VIDEO"""

    frame_captured = Signal(np.ndarray, str, list)  # (frame, category, detections)
    stats_updated = Signal(dict)
    collection_completed = Signal()
    progress_updated = Signal(int, str)  # (progress_percent, message)
    timeline_updated = Signal(int, float)  # (total_frames, fps) for video timeline
    video_seek_requested = Signal(int)  # (target_frame) for thread-safe video seeking
    frame_position_changed = Signal(int)  # (current_frame) for timeline updates during playback

    def __init__(self, config, model=None):
        super().__init__()
        self.config = config
        
        # Validate và set model với error handling tốt hơn
        try:
            if model is not None:
                # Kiểm tra model có hợp lệ không (có method predict hoặc __call__)
                if hasattr(model, 'predict') or hasattr(model, '__call__'):
                    self.model = model
                    print(f"✅ Model loaded successfully in DataCollectionWorker")
                else:
                    print(f"⚠️ Invalid model object, continuing without model")
                    self.model = None
            else:
                self.model = None
                print("ℹ️ No model provided, continuing without detection features")
        except Exception as e:
            print(f"⚠️ Error validating model: {e}, continuing without model")
            self.model = None
        
        self.confidence = 0.8  # Default confidence score
        self.save_interval = config.get('save_interval', 1.0)
        self.running = False
        self.show_detections = False  # Control whether to show detection results on frame (default OFF)
        self.enable_recognition_visualization = False  # Control real-time recognition visualization

        # Store current video path for recovery
        self.current_video_path = None

        # Track last emitted frame position to avoid duplicate signals
        self._last_emitted_frame = -1

        # NEW: Frame save interval settings
        self.frame_save_interval = config.get('frame_save_interval', 1.0)
        self.frame_save_enabled = config.get('frame_save_enabled', True)
        self.last_save_time = 0  # Thời gian lưu frame cuối cùng

        # NEW: Auto-save to category folder settings
        self.auto_save_enabled = config.get('auto_save_enabled', False)
        self.auto_save_directory = config.get('auto_save_directory', '')
        self.auto_save_clean_folder = config.get('auto_save_clean_folder', True)

        # Video buffer for auto-save when export_type is 'video'
        self.video_frames_by_category = defaultdict(list)  # {category: [frames]}
        self.video_frame_timestamps_by_category = defaultdict(
            list)  # {category: [timestamps]} - FIX: Lưu timestamp để tính FPS thực tế
        self.video_frame_count_by_category = defaultdict(int)  # {category: count}
        self.video_batch_size = 999999  # Tạo 1 file video duy nhất - không chia nhỏ
        self.video_recording_start_time = None  # Thời gian bắt đầu record video
        self.video_recording_delay = 5.0  # Delay 5 giây trước khi bắt đầu record

        # NEW: Auto Split Video settings
        self.auto_split_enabled = config.get('auto_split_enabled', False)
        self.auto_split_directory = config.get('auto_split_directory', '')
        # Video buffer cho auto split - lưu tất cả frames từ khi bắt đầu record
        self.auto_split_video_buffer = []  # List of frames for current recording session
        self.auto_split_frame_timestamps = []  # Timestamps for FPS calculation
        self.auto_split_recording = False  # Flag to track if we're recording for split
        self.auto_split_recording_start_time = None  # Thời gian bắt đầu recording (sau delay 3 giây)
        self.auto_split_recording_delay = 3.0  # Delay 3 giây trước khi bắt đầu record
        self.auto_split_counter = {'redwin': 0, 'bluewin': 0, 'unknown': 0}  # Counters for each type
        self.auto_split_lock = threading.Lock()  # Lock for thread-safe operations
        self.auto_split_processing = False  # Flag to prevent multiple simultaneous splits

        # NEW: Async video saving properties
        self.video_save_queue = queue.Queue()  # Queue for async video saving
        self.video_save_threads = []  # List of video save threads
        self.video_save_timeout = 30  # Timeout for video saving (seconds)
        self.is_saving_video = False  # Flag to track if video saving is in progress
        self.fps_cache = {}  # Cache for FPS calculations

        # NEW: Recognition Visualization properties
        self.enable_recognition_visualization = config.get('enable_recognition_visualization', False)
        self._current_detections = []  # Store current frame detections for real-time display

        # NEW: Video seeking lock for thread safety
        self.video_seek_lock = threading.Lock()
        self.video_seeking = False  # Flag to track seek operation status
        self.video_pause_flag = threading.Event()  # Event to pause video reading during seek
        self.video_pause_flag.set()  # Initially not paused

        self.collection_mode = config.get('collection_mode', 'screen')
        self.preprocessing_enabled = config.get('preprocessing_enabled', True)

        # Ensure default values for aspect ratio settings
        if 'target_width' not in config:
            config['target_width'] = 800
        if 'target_height' not in config:
            config['target_height'] = 533
        if 'aspect_ratio' not in config:
            config['aspect_ratio'] = '3:2'

        # Ensure data collection method is valid
        if 'data_collection_method' not in config:
            config['data_collection_method'] = 'opencv'
        elif config['data_collection_method'] not in ['opencv', 'yolo8']:
            config['data_collection_method'] = 'opencv'  # Fallback to valid value

        if 'target_image_size' not in config:
            config['target_image_size'] = config['target_height']

        # Debug: Print validated config
        print(f"🔧 DataCollectionWorker initialized: method={config.get('data_collection_method')}, "
              f"size={config.get('target_width')}x{config.get('target_height')}, "
              f"ratio={config.get('aspect_ratio')}")

        # Data storage
        self.frames_buffer = deque(maxlen=config.get('buffer_size', 100))
        self.metadata_buffer = deque(maxlen=config.get('buffer_size', 100))
        self.current_category = config.get('default_category', 'default')

        # Statistics
        self.total_frames_collected = 0
        self.start_time = None
        self.fps_counter = deque(maxlen=30)  # Track FPS over 30 frames

        # Capture sources
        self.camera = None
        self.video_capture = None
        self.screen_capture = None
        self.web_capture = None  # NEW: Web capture

        self._setup_capture_source()

    def _setup_capture_source(self):
        """Thiết lập nguồn capture - MỞ RỘNG HỖ TRỢ WEB"""
        try:
            if self.collection_mode == 'camera':
                camera_id = self.config.get('camera_id', 0)
                self.camera = cv2.VideoCapture(camera_id)
                if not self.camera.isOpened():
                    raise Exception(f"Cannot open camera {camera_id}")

            elif self.collection_mode == 'video':
                video_path = self.config.get('video_path')
                if not video_path or not os.path.exists(video_path):
                    raise Exception("Invalid video path")
                self.video_capture = cv2.VideoCapture(video_path)
                if not self.video_capture.isOpened():
                    raise Exception(f"Cannot open video: {video_path}")

                # Lấy thông tin video để cập nhật timeline
                total_frames = int(self.video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
                original_fps = self.video_capture.get(cv2.CAP_PROP_FPS)

                # Store video info for later use
                self._video_total_frames = total_frames
                self._video_fps = original_fps if original_fps > 0 else 30.0

                # FIX: Đảm bảo timeline được cập nhật ngay khi mở video
                if total_frames > 0 and original_fps > 0:
                    self.timeline_updated.emit(total_frames, original_fps)
                    print(f"📹 Video timeline: {total_frames} frames, {original_fps:.2f} FPS")
                    # Emit initial frame position
                    try:
                        initial_frame = int(self.video_capture.get(cv2.CAP_PROP_POS_FRAMES))
                        self.frame_position_changed.emit(initial_frame)
                    except:
                        pass
                else:
                    print(f"⚠️ Invalid video info: frames={total_frames}, fps={original_fps}")

                if original_fps > 0:
                    self.config['original_video_fps'] = original_fps
                    print(f"📹 Original video FPS: {original_fps:.2f}, Total frames: {total_frames}")

            elif self.collection_mode == 'screen':
                if PYAUTOGUI_AVAILABLE:
                    screen_size = pyautogui.size()
                    self.screen_width, self.screen_height = screen_size.width, screen_size.height
                else:
                    # Fallback to fixed resolution
                    self.screen_width, self.screen_height = 1920, 1080

            elif self.collection_mode == 'web':
                # NEW: Web video setup với QWebEngineView - VỚI SAFETY WRAPPER
                web_url = self.config.get('web_url', '')
                web_view = self.config.get('web_view', None)

                print(f"Initializing web capture for URL: {web_url}")

                # Không tự động đặt original_video_fps cho web video
                # Thay vào đó, để hệ thống xác định FPS thực tế trong quá trình capture
                # Điều này cho phép phát hiện FPS thực tế từ video web thay vì dùng giá trị cố định
                web_target_fps = self.config.get('target_fps', 23.81)
                use_original_fps = self.config.get('use_original_fps', False)
                print(f"📹 Web video initial target FPS: {web_target_fps:.2f}")
                if use_original_fps:
                    print("📹 Using original FPS from video (will be detected automatically)")
                # Lưu ý: Không đặt self.config['original_video_fps'] ở đây để tránh ghi đè FPS thực tế

                # SAFETY WRAPPER: Bảo vệ khỏi crash do WebCapture
                try:
                    self.web_capture = WebCapture(web_url, web_view)

                    # Web capture được coi là ready nếu đã khởi tạo
                    if not self.web_capture.is_ready():
                        print("Web capture initialized in placeholder mode")
                        # Vẫn tiếp tục với placeholder

                except Exception as web_capture_error:
                    print(f"❌ WebCapture initialization failed: {web_capture_error}")
                    print("🔧 Creating fallback WebCapture without web_view...")

                    # Tạo WebCapture không có web_view
                    try:
                        self.web_capture = WebCapture(web_url, None)
                        print("✅ Fallback WebCapture created successfully")
                    except Exception as fallback_error:
                        print(f"❌ Even fallback failed: {fallback_error}")
                        # Đặt web_capture = None để tránh crash
                        self.web_capture = None

        except Exception as e:
            print(f"Error setting up capture source: {e}")
            # Không throw exception để ứng dụng vẫn có thể chạy
            print("Continuing with available capture sources...")

    def run(self):
        """Main collection loop - ENHANCED WITH SMART FRAME SKIPPING"""
        self.running = True
        self.start_time = time.time()
        self.last_save_time = self.start_time  # Khởi tạo thời gian lưu
        # Reset video recording start time khi bắt đầu collection mới
        self.video_recording_start_time = None

        # DEBUG: Check recognition visualization state
        print(f"🚀 Worker started - Recognition Visualization: {self.enable_recognition_visualization}")
        print(f"🔧 Worker confidence: {self.confidence}")
        print(f"🎨 Show detections: {self.show_detections}")
        print(f"🤖 Model loaded: {self.model is not None}")

        if self.auto_save_enabled and self.auto_save_directory:
            self._initialize_auto_save()

        # OPTIMIZATION: Tính toán interval chính xác
        target_fps = self.config.get('target_fps', 15)  # Giảm mặc định xuống 15 FPS
        use_original_fps = self.config.get('use_original_fps', False)
        
        # FIX: Luôn detect và lưu original_video_fps từ web_capture (nếu có) để đảm bảo tốc độ bằng video gốc
        if self.collection_mode == 'web' and hasattr(self, 'web_capture') and self.web_capture:
            # Retry để đợi FPS được detect (có thể mất vài giây)
            max_retries = 10
            retry_count = 0
            original_fps = 0
            
            while retry_count < max_retries and original_fps <= 0:
                original_fps = self.web_capture.get_original_fps()
                if original_fps > 0:
                    break
                retry_count += 1
                if retry_count < max_retries:
                    time.sleep(0.5)  # Đợi 0.5 giây trước khi retry
            
            if original_fps > 0:
                # Luôn lưu original_video_fps vào config để dùng khi lưu video
                self.config['original_video_fps'] = original_fps
                print(f"📹 Detected original video FPS from web: {original_fps:.2f} (after {retry_count} retries)")
                # Nếu use_original_fps được bật, dùng ngay cho target_fps
                if use_original_fps:
                    target_fps = original_fps
                    print(f"📹 Using original video FPS for capture: {target_fps:.2f}")
            else:
                print(f"⚠️ Could not detect original video FPS after {max_retries} retries, using target_fps")

        # NEW: Với chế độ video file, luôn dùng FPS gốc từ file để tránh phát nhanh
        if self.collection_mode == 'video':
            try:
                video_fps = 0.0
                if self.video_capture and self.video_capture.isOpened():
                    video_fps = float(self.video_capture.get(cv2.CAP_PROP_FPS))
                # Fallback vào metadata đã lưu
                if video_fps <= 0:
                    video_fps = float(getattr(self, '_video_fps', 0.0))
                if video_fps > 0:
                    target_fps = video_fps
                    print(f"🎞️ Video mode: Forcing target FPS to original: {target_fps:.2f}")
            except Exception as e:
                print(f"⚠️ Failed to read original FPS for video mode: {e}")

        frame_interval = 1.0 / target_fps

        # OPTIMIZATION: Biến để theo dõi thời gian thực tế
        last_frame_time = time.time()

        # KHỞI TẠO BIẾN TRƯỚC để tránh lỗi referenced before assignment
        target_width = self.config.get('target_width', 800)
        target_height = self.config.get('target_height', 533)

        # SMART FRAME SKIPPING VARIABLES
        frame_skip_counter = 0
        # NEW: Tắt skip cho chế độ video để giữ nguyên tốc độ phát
        adaptive_skip_rate = 1 if self.collection_mode == 'video' else 3  # Video: không skip

        try:
            while self.running:
                current_time = time.time()
                elapsed = current_time - last_frame_time

                # OPTIMIZATION: Chỉ capture frame khi đủ thời gian
                if elapsed >= frame_interval:
                    # Capture frame (luôn capture để có motion data)
                    frame = self._capture_frame()
                    if frame is None:
                        break

                    # Process frame
                    processed_frame = self._preprocess_frame(frame)
                    if processed_frame is None:
                        print("⚠️ Preprocessing returned None, skipping frame")
                        continue

                    # Emit frame position cho video mode (sau khi đã đọc và xử lý frame)
                    if self.collection_mode == 'video' and self.video_capture and self.video_capture.isOpened():
                        try:
                            # Đọc frame position hiện tại (sau khi read(), position là frame tiếp theo)
                            next_frame = int(self.video_capture.get(cv2.CAP_PROP_POS_FRAMES))
                            # Frame vừa đọc là frame trước frame tiếp theo
                            current_frame = max(0, next_frame - 1)

                            # Luôn emit signal để đảm bảo timeline được cập nhật (không check thay đổi)
                            # Vì có thể có vấn đề với việc so sánh hoặc UI cần được refresh
                            self._last_emitted_frame = current_frame
                            self.frame_position_changed.emit(current_frame)

                            # Debug: chỉ in mỗi 30 frame để tránh spam console
                            if current_frame % 30 == 0:
                                total = getattr(self, '_video_total_frames', 0)
                                print(f"[WORKER] Emitting frame position: {current_frame}/{total}")
                        except Exception as e:
                            # Log error để debug
                            if not hasattr(self, '_frame_position_error_count'):
                                self._frame_position_error_count = 0
                            self._frame_position_error_count += 1
                            if self._frame_position_error_count <= 5 or self._frame_position_error_count % 100 == 0:
                                print(f"⚠️ [WORKER] Frame position error ({self._frame_position_error_count}): {e}")
                                if self._frame_position_error_count <= 3:
                                    import traceback
                                    traceback.print_exc()

                    # NEW: Real-time recognition detection if enabled
                    if self.enable_recognition_visualization and self.model:
                        # print(f"🔍 Running detection - Model: {self.model is not None}, Confidence: {self.confidence}")
                        try:
                            self._current_detections = self._perform_realtime_detection(processed_frame)
                            # print(f"🔍 Real-time detection: {len(self._current_detections)} objects found")

                            # Vẽ detections lên frame nếu bật Show Detection và KHÔNG ở chế độ Auto Split
                            if self.show_detections and not self.auto_split_enabled:
                                processed_frame = self._draw_detections_on_frame(processed_frame,
                                                                                 self._current_detections)
                                # print(f"🎨 Drew {len(self._current_detections)} detections on frame")
                            else:
                                print("🎨 Show Detection is OFF, not drawing detections")

                        except Exception as e:
                            print(f"❌ Detection error in main flow: {e}")
                            self._current_detections = []
                    else:
                        # if not self.enable_recognition_visualization:
                        #     print("🚫 Recognition visualization is DISABLED")
                        # elif not self.model:
                        #     print("🚫 No model loaded for detection")
                        self._current_detections = []

                    # NEW: Auto Split Video logic
                    if self.auto_split_enabled and self.auto_split_directory:
                        # Khởi tạo thời gian bắt đầu recording nếu chưa có
                        if self.auto_split_recording_start_time is None:
                            self.auto_split_recording_start_time = current_time
                            print(f"🎬 Auto Split: Recording will start in {self.auto_split_recording_delay} seconds...")

                        # Kiểm tra delay 3 giây trước khi bắt đầu record
                        elapsed_time = current_time - self.auto_split_recording_start_time
                        should_record_auto_split = elapsed_time >= self.auto_split_recording_delay

                        # Bắt đầu recording nếu chưa bắt đầu (sau delay)
                        if should_record_auto_split and not self.auto_split_recording:
                            self.auto_split_recording = True
                            self.auto_split_video_buffer = []
                            self.auto_split_frame_timestamps = []
                            print("🎬 Auto Split: Started recording video buffer (after 3s delay)")

                        # Lưu frame vào buffer (chỉ khi đã qua delay và không đang xử lý split)
                        if should_record_auto_split and not self.auto_split_processing:
                            with self.auto_split_lock:
                                self.auto_split_video_buffer.append(processed_frame.copy())
                                self.auto_split_frame_timestamps.append(current_time)

                        # Kiểm tra detections cho redwin/bluewin/end (chỉ khi đã bắt đầu recording)
                        if should_record_auto_split and self._current_detections and not self.auto_split_processing:
                            detection_names = [det.get('name', '').lower() for det in self._current_detections]
                            split_type = None

                            # Ưu tiên redwin và bluewin
                            if 'redwin' in detection_names:
                                split_type = 'redwin'
                            elif 'bluewin' in detection_names:
                                split_type = 'bluewin'
                            elif 'end' in detection_names:
                                # Chỉ split với "end" nếu không có redwin/bluewin
                                split_type = 'unknown'

                            # Nếu phát hiện trigger, thực hiện split
                            if split_type:
                                print(f"🎯 Auto Split: Detected {split_type}, triggering split...")
                                # Tạm dừng recording để xử lý split
                                self.auto_split_processing = True
                                # Xử lý split trong thread riêng để không treo UI
                                threading.Thread(
                                    target=self._process_auto_split,
                                    args=(split_type,),
                                    daemon=True
                                ).start()

                    # Smart frame skipping logic (KHÔNG áp dụng cho video file)
                    if self.collection_mode != 'video':
                        frame_skip_counter += 1
                        if frame_skip_counter % adaptive_skip_rate != 0:
                            continue  # Skip frame này
                        # Adaptive skip rate based on motion
                        motion_level = self._calculate_motion_level()
                        adaptive_skip_rate = max(1, min(5, int(3 / (motion_level + 0.1))))

                    # NEW: Kiểm tra xem có nên lưu frame này không
                    should_save_frame = True
                    if self.frame_save_enabled:
                        should_save_frame = self._should_capture_frame(current_time)

                    # Chỉ lưu frame vào buffer nếu đủ thời gian
                    if should_save_frame:
                        # CẬP NHẬT: Sử dụng processed_frame an toàn
                        if processed_frame is not None:
                            target_width = processed_frame.shape[1]
                            target_height = processed_frame.shape[0]
                        else:
                            # Fallback values nếu processed_frame là None
                            target_width = self.config.get('target_width', 800)
                            target_height = self.config.get('target_height', 533)

                    # Store data
                    timestamp = time.time()
                    metadata = {
                        'timestamp': timestamp,
                        'category': self.current_category,
                        'frame_number': self.total_frames_collected,
                        'fps': self._calculate_fps(),
                        'resolution': f"{frame.shape[1]}x{frame.shape[0]}",
                        'collection_mode': self.collection_mode,
                        'data_collection_method': self.config.get('data_collection_method', 'opencv'),
                        'target_size': f"{target_width}x{target_height}",  # <-- Sử dụng biến đã được khởi tạo
                        'maintain_aspect_ratio': self.config.get('maintain_aspect_ratio', True)
                    }

                    self.frames_buffer.append(processed_frame)
                    self.metadata_buffer.append(metadata)
                    self.total_frames_collected += 1

                    if self.auto_save_enabled and should_save_frame:
                        self._auto_save_frame(processed_frame, self.current_category, self.total_frames_collected)

                    # Emit signals
                    # NEW: Include detections if recognition visualization is enabled
                    current_detections = getattr(self, '_current_detections', [])
                    self.frame_captured.emit(processed_frame, self.current_category, current_detections)

                    # Update stats periodically (giảm tần suất)
                    if self.total_frames_collected % 20 == 0:  # Tăng từ 10 lên 20
                        self._emit_stats()

                    # Cập nhật thời gian lưu frame nếu đã lưu
                    if should_save_frame:
                        self.last_save_time = current_time

                    # OPTIMIZATION: Cập nhật thời gian frame cuối
                    last_frame_time = current_time
                else:
                    # OPTIMIZATION: Nghỉ ngắn để giảm CPU usage
                    time.sleep(0.001)  # 1ms sleep

        except Exception as e:
            error_msg = f"Collection error: {e}"
            print(f"❌ {error_msg}")
            import traceback
            error_trace = traceback.format_exc()
            print(f"❌ Full traceback:\n{error_trace}")
            logger.error(f"Collection error: {error_trace}")
        finally:
            # Lưu tất cả video buffers còn lại trước khi hoàn thành
            try:
                self._finalize_video_saves()
            except Exception as finalize_err:
                print(f"⚠️ Error in _finalize_video_saves: {finalize_err}")
            
            try:
                self._cleanup()
            except Exception as cleanup_err:
                print(f"⚠️ Error in _cleanup: {cleanup_err}")
            
            try:
                self.collection_completed.emit()
            except Exception as emit_err:
                print(f"⚠️ Error emitting collection_completed signal: {emit_err}")

    def _initialize_auto_save(self):
        """Khởi tạo thư mục auto-save và làm sạch nếu cần"""
        try:
            category_dir = Path(self.auto_save_directory) / self.current_category
            category_dir.mkdir(parents=True, exist_ok=True)

            if self.auto_save_clean_folder:
                # Làm sạch thư mục nếu đã tồn tại
                for file_path in category_dir.glob("*.*"):
                    try:
                        if file_path.is_file():
                            file_path.unlink()
                    except Exception as e:
                        print(f"⚠️ Không thể xóa file {file_path}: {e}")

                print(f"✅ Đã làm sạch thư mục: {category_dir}")

            print(f"✅ Auto-save initialized for category: {self.current_category}")

        except Exception as e:
            print(f"❌ Lỗi khởi tạo auto-save: {e}")

    def _auto_save_frame(self, frame, category, frame_number):
        """Tự động lưu frame vào thư mục category - hỗ trợ cả image và video"""
        try:
            if not self.auto_save_enabled or not self.auto_save_directory:
                return

            # Kiểm tra export_type từ config
            export_type = self.config.get('export_type', 'image')

            if export_type == 'video':
                # Kiểm tra delay 2 giây trước khi bắt đầu record
                current_time = time.time()
                if self.video_recording_start_time is None:
                    self.video_recording_start_time = current_time
                    print(f"🎬 Video recording will start in {self.video_recording_delay} seconds...")
                    return

                elapsed_time = current_time - self.video_recording_start_time
                if elapsed_time < self.video_recording_delay:
                    # Chưa đến thời gian bắt đầu record, bỏ qua frame này
                    return

                # Lưu vào video buffer (sau delay 2 giây) - FIX: Lưu cả timestamp để tính FPS thực tế
                self.video_frames_by_category[category].append(frame.copy())
                self.video_frame_timestamps_by_category[category].append(current_time)  # Lưu timestamp
                self.video_frame_count_by_category[category] += 1

                # Tạo video khi đủ batch_size frames
                if self.video_frame_count_by_category[category] >= self.video_batch_size:
                    self._save_video_batch(category)
            else:
                # Lưu hình ảnh như bình thường
                category_dir = Path(self.auto_save_directory) / category
                category_dir.mkdir(parents=True, exist_ok=True)

                # Lấy image format từ config (mặc định JPG)
                image_format = self.config.get('image_format', 'JPG').upper()
                ext = '.jpg' if image_format == 'JPG' else '.png'

                filename = f"{category}_{frame_number:06d}{ext}"
                filepath = category_dir / filename

                # Sử dụng tham số chất lượng cho JPG
                if image_format == 'JPG':
                    success = cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                else:  # PNG
                    success = cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])

                if success:
                    print(f"💾 Auto-saved: {filename}")
                else:
                    print(f"❌ Failed to auto-save: {filename}")

        except Exception as e:
            print(f"❌ Auto-save error: {e}")

    def _process_auto_split(self, split_type):
        """Xử lý auto split video trong thread riêng để không treo UI"""
        try:
            print(f"🎬 Auto Split: Processing {split_type} split...")

            # Lấy frames và timestamps từ buffer (thread-safe)
            with self.auto_split_lock:
                if not self.auto_split_video_buffer:
                    print("⚠️ Auto Split: Buffer is empty, skipping split")
                    self.auto_split_processing = False
                    return

                frames_to_save = self.auto_split_video_buffer.copy()
                timestamps_to_save = self.auto_split_frame_timestamps.copy()

                # Clear buffer để bắt đầu recording mới
                self.auto_split_video_buffer = []
                self.auto_split_frame_timestamps = []

            # NEW: Bỏ qua nếu tổng số frame quá ít (< 10)
            if len(frames_to_save) < 10:
                print(f"⏭️ Auto Split: Skipped saving - too few frames ({len(frames_to_save)} < 10)")
                self.auto_split_processing = False
                return

            if not frames_to_save:
                print("⚠️ Auto Split: No frames to save")
                self.auto_split_processing = False
                return

            # Tính FPS từ timestamps
            if len(timestamps_to_save) > 1:
                total_time = timestamps_to_save[-1] - timestamps_to_save[0]
                fps = len(timestamps_to_save) / total_time if total_time > 0 else 30.0
                fps = max(15.0, min(60.0, fps))  # Clamp FPS between 15-60
            else:
                fps = 30.0  # Default FPS

            # Lấy kích thước frame
            if frames_to_save[0] is not None:
                height, width = frames_to_save[0].shape[:2]
            else:
                print("❌ Auto Split: Invalid frame size")
                self.auto_split_processing = False
                return

            # Tạo tên file theo format: {type}_{day.mon.time}_number.mp4
            now = datetime.now()
            day = now.day
            mon = now.month
            hour = now.hour
            minute = now.minute

            # Tăng counter sau khi đã xác nhận hợp lệ
            self.auto_split_counter[split_type] += 1
            number = self.auto_split_counter[split_type]

            # Format: redwin_11.11.08.12_01.mp4
            filename = f"{split_type}_{day:02d}.{mon:02d}.{hour:02d}.{minute:02d}_{number:02d}.mp4"

            # Tạo đường dẫn đầy đủ
            output_path = os.path.join(self.auto_split_directory, filename)

            # Đảm bảo thư mục tồn tại
            os.makedirs(self.auto_split_directory, exist_ok=True)

            # Lưu video
            print(f"💾 Auto Split: Saving video to {output_path} ({len(frames_to_save)} frames, {fps:.2f} FPS)")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            if not out.isOpened():
                print(f"❌ Auto Split: Failed to open video writer for {output_path}")
                self.auto_split_processing = False
                return

            for frame in frames_to_save:
                if frame is not None:
                    out.write(frame)

            out.release()
            print(f"✅ Auto Split: Video saved successfully: {filename} ({len(frames_to_save)} frames)")

            # Reset processing flag và buffer để tiếp tục recording cho trận tiếp theo
            self.auto_split_processing = False
            # Reset recording start time để bắt đầu delay 3 giây cho trận tiếp theo
            self.auto_split_recording_start_time = None
            self.auto_split_recording = False
            print(f"🔄 Auto Split: Ready for next recording cycle (will start after 3s delay)")

        except Exception as e:
            print(f"❌ Auto Split error: {e}")
            import traceback
            traceback.print_exc()
            self.auto_split_processing = False

    def _save_video_batch(self, category):
        """Lưu batch video từ buffer - PHIÊN BẢN BẤT ĐỒNG BỘ VỚI CACHE FPS"""
        try:
            if category not in self.video_frames_by_category or len(self.video_frames_by_category[category]) == 0:
                return

            # Sử dụng hàm lưu batch bất đồng bộ mới
            self._save_video_batch_async(category)

        except Exception as e:
            print(f"❌ Error saving video batch: {e}")

    def _finalize_video_saves(self):
        """Lưu tất cả video buffers còn lại khi dừng collection - sử dụng FPS thực tế"""
        try:
            # Đánh dấu đang lưu video
            self.is_saving_video = True

            # Tính FPS thực tế - ưu tiên FPS gốc nếu khả dụng
            original_video_fps = self.config.get('original_video_fps', 0)

            # Tạo danh sách các category cần lưu
            categories_to_save = []
            for category in list(self.video_frames_by_category.keys()):
                if len(self.video_frames_by_category[category]) > 0:
                    categories_to_save.append(category)

            if not categories_to_save:
                return

            total_categories = len(categories_to_save)
            print(f"📹 Đang lưu {total_categories} video cuối cùng...")

            # Phát tín hiệu bắt đầu lưu video
            self.progress_updated.emit(0, f"Đang lưu {total_categories} video cuối cùng...")

            # FIX: Tính FPS dựa trên thời gian thực tế từ timestamps cho mỗi category
            for idx, category in enumerate(categories_to_save):
                try:
                    # Cập nhật progress
                    progress = int((idx / total_categories) * 50)  # 0-50% cho giai đoạn chuẩn bị
                    self.progress_updated.emit(progress, f"Đang xử lý video {category}...")

                    category_dir = Path(self.auto_save_directory) / category
                    category_dir.mkdir(parents=True, exist_ok=True)

                    video_filename = f"{category}_final.mp4"
                    video_path = category_dir / video_filename

                    frames = self.video_frames_by_category[category]
                    timestamps = self.video_frame_timestamps_by_category[category]

                    # FIX: Ưu tiên original_video_fps trước tiên để đảm bảo tốc độ bằng video gốc
                    final_fps = 15  # Giá trị mặc định
                    original_video_fps = self.config.get('original_video_fps', 0)
                    
                    # ƯU TIÊN 1: Sử dụng original_video_fps nếu có (đảm bảo tốc độ bằng video gốc)
                    if original_video_fps > 0:
                        final_fps = original_video_fps
                        print(f"🎬 Using original video FPS: {final_fps:.2f} (ensures same speed as source)")
                    else:
                        # ƯU TIÊN 2: Tính FPS từ timestamps nếu không có original_video_fps
                        def _robust_fps_from_timestamps(ts_list):
                            try:
                                if not ts_list or len(ts_list) < 2:
                                    return None
                                diffs = []
                                for i in range(1, len(ts_list)):
                                    dt = ts_list[i] - ts_list[i-1]
                                    if dt > 0:
                                        diffs.append(dt)
                                if not diffs:
                                    return None
                                import statistics
                                median_dt = statistics.median(diffs)
                                if median_dt <= 0:
                                    return None
                                fps_est = 1.0 / median_dt
                                # Snap về các FPS chuẩn nếu gần
                                common = [24000/1001, 24.0, 25.0, 30000/1001, 30.0, 50.0, 60000/1001, 60.0]
                                best = min(common, key=lambda x: abs(x - fps_est))
                                if abs(best - fps_est) / fps_est < 0.005 or abs(best - fps_est) < 0.1:
                                    fps_est = best
                                # Giới hạn an toàn
                                if fps_est < 1.0:
                                    fps_est = 1.0
                                if fps_est > 120.0:
                                    fps_est = 120.0
                                return fps_est
                            except Exception:
                                return None

                        # Tính FPS từ timestamps nếu có đủ dữ liệu
                        if len(timestamps) >= 2 and len(frames) > 1:
                            fps_from_ts = _robust_fps_from_timestamps(timestamps)
                            if fps_from_ts is not None:
                                final_fps = fps_from_ts
                                print(f"🎬 Using robust FPS from timestamps: {final_fps:.5f}")
                            else:
                                time_span = timestamps[-1] - timestamps[0]
                                print(f"⚠️ Unable to compute robust FPS, timespan={time_span:.3f}s; using fallback logic")
                        
                        # ƯU TIÊN 3: Fallback về target_fps nếu không tính được từ timestamps
                        if final_fps == 15:  # Nếu vẫn là giá trị mặc định
                            target_fps = self.config.get('target_fps', 15)
                            if self.collection_mode == 'web':
                                # Giới hạn FPS cho web để tránh video phát quá nhanh
                                final_fps = max(10, min(target_fps, 20))
                            else:
                                final_fps = target_fps if target_fps > 0 else 15
                            print(f"🎬 Using fallback target FPS: {final_fps:.2f}")

                    # Cập nhật progress trước khi lưu
                    progress = int((idx / total_categories) * 50) + 25  # 25-75% cho giai đoạn lưu
                    self.progress_updated.emit(progress, f"Đang lưu video {category}...")

                    # Lưu video với FPS thực tế
                    if self.save_video(str(video_path), frames, fps=final_fps):
                        print(f"💾 Final video saved: {video_filename} ({len(frames)} frames, {final_fps:.2f} FPS)")
                        self.video_frames_by_category[category] = []
                        self.video_frame_timestamps_by_category[category] = []  # FIX: Xóa cả timestamps
                        self.video_frame_count_by_category[category] = 0

                        # Cập nhật progress sau khi lưu xong
                        progress = int(((idx + 1) / total_categories) * 50) + 50  # 50-100% cho hoàn thành
                        self.progress_updated.emit(progress, f"Đã lưu xong video {category}")
                    else:
                        print(f"❌ Failed to save final video: {video_filename}")
                        self.progress_updated.emit(progress, f"Lỗi khi lưu video {category}")

                except Exception as e:
                    print(f"❌ Error finalizing video for {category}: {e}")
                    self.progress_updated.emit(int(((idx + 1) / total_categories) * 100),
                                               f"Lỗi khi lưu video {category}")

            # Hoàn thành
            self.progress_updated.emit(100, f"Đã lưu xong {total_categories} video cuối cùng")

        except Exception as e:
            print(f"❌ Error finalizing video saves: {e}")
            self.progress_updated.emit(0, f"Lỗi khi lưu video: {str(e)}")
        finally:
            self.is_saving_video = False

    def _save_video_async(self, output_path, frames, fps=None, category=None):
        """Lưu video bất đồng bộ để tránh chặn UI"""
        try:
            # Thêm vào queue để xử lý bất đồng bộ
            save_task = {
                'output_path': output_path,
                'frames': frames,
                'fps': fps,
                'category': category,
                'timestamp': time.time()
            }
            self.video_save_queue.put(save_task)

            # Khởi động thread xử lý nếu chưa có
            if not any(thread.is_alive() for thread in self.video_save_threads):
                save_thread = threading.Thread(target=self._process_video_save_queue, daemon=True)
                save_thread.start()
                self.video_save_threads.append(save_thread)

            return True
        except Exception as e:
            print(f"❌ Error queueing async video save: {e}")
            return False

    def _process_video_save_queue(self):
        """Xử lý queue lưu video bất đồng bộ"""
        while self.running or not self.video_save_queue.empty():
            try:
                # Lấy task từ queue với timeout
                save_task = self.video_save_queue.get(timeout=1.0)

                # Lưu video với timeout
                start_time = time.time()
                success = self._save_video_with_timeout(
                    save_task['output_path'],
                    save_task['frames'],
                    save_task['fps'],
                    save_task['category']
                )

                elapsed = time.time() - start_time
                if success:
                    print(f"✅ Async video saved in {elapsed:.2f}s: {save_task['output_path']}")
                else:
                    print(f"❌ Async video save failed after {elapsed:.2f}s: {save_task['output_path']}")

            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ Error processing video save queue: {e}")

    def _save_video_with_timeout(self, output_path, frames, fps=None, category=None):
        """Lưu video với timeout để tránh treo"""
        result = {'success': False, 'error': None}

        def save_worker():
            try:
                # Gọi hàm save_video chính
                success = self.save_video(output_path, frames, fps)
                result['success'] = success
            except Exception as e:
                result['error'] = str(e)
                print(f"❌ Video save worker error: {e}")

        # Tạo thread để lưu video
        save_thread = threading.Thread(target=save_worker, daemon=True)
        save_thread.start()

        # Chờ với timeout
        save_thread.join(timeout=self.video_save_timeout)

        if save_thread.is_alive():
            print(f"⚠️ Video save timeout after {self.video_save_timeout}s: {output_path}")
            return False

        if result['error']:
            print(f"❌ Video save error: {result['error']}")
            return False

        return result['success']

    def _get_cached_fps(self, category):
        """Lấy FPS từ cache để tối ưu hiệu suất"""
        cache_key = f"{category}_{self.collection_mode}"

        # Kiểm tra cache còn hiệu lực (trong vòng 5 phút)
        if cache_key in self.fps_cache:
            cached_value, timestamp = self.fps_cache[cache_key]
            if time.time() - timestamp < 300:  # 5 phút
                return cached_value

        # Tính toán FPS mới
        fps = self._calculate_optimal_fps(category)

        # Lưu vào cache
        self.fps_cache[cache_key] = (fps, time.time())
        return fps

    def _calculate_optimal_fps(self, category):
        """Tính toán FPS tối ưu cho category - ƯU TIÊN original_video_fps để đảm bảo tốc độ bằng video gốc"""
        try:
            # ƯU TIÊN 1: Sử dụng original_video_fps nếu có (đảm bảo tốc độ bằng video gốc)
            original_video_fps = self.config.get('original_video_fps', 0)
            if original_video_fps > 0:
                return original_video_fps

            # ƯU TIÊN 2: Tính FPS từ timestamps nếu không có original_video_fps
            timestamps = self.video_frame_timestamps_by_category.get(category, [])
            frames = self.video_frames_by_category.get(category, [])

            if len(timestamps) >= 2 and len(frames) > 1:
                time_span = timestamps[-1] - timestamps[0]
                if time_span > 0.1:
                    actual_fps = (len(frames) - 1) / time_span
                    # Giới hạn FPS trong khoảng hợp lý
                    return max(1.0, min(actual_fps, 60.0))

            # ƯU TIÊN 3: Fallback về target_fps
            target_fps = self.config.get('target_fps', 15)
            if self.collection_mode == 'web':
                return max(10, min(target_fps, 20))

            return target_fps if target_fps > 0 else 15

        except Exception as e:
            print(f"⚠️ Error calculating optimal FPS: {e}")
            return self.config.get('target_fps', 15)

    def _save_video_batch_async(self, category):
        """Lưu video batch bất đồng bộ"""
        try:
            if len(self.video_frames_by_category[category]) == 0:
                return

            # Cập nhật progress bắt đầu lưu batch
            self.progress_updated.emit(0, f"Đang lưu batch video {category}...")

            # Tính FPS tối ưu
            final_fps = self._get_cached_fps(category)

            # Tạo đường dẫn
            category_dir = Path(self.auto_save_directory) / category
            category_dir.mkdir(parents=True, exist_ok=True)

            video_filename = f"{category}_batch_{int(time.time())}.mp4"
            video_path = category_dir / video_filename

            # Lấy frames và timestamps hiện tại
            frames = self.video_frames_by_category[category].copy()

            # Cập nhật progress trước khi clear buffer
            self.progress_updated.emit(25, f"Đang chuẩn bị {len(frames)} frames cho batch {category}...")

            # Xóa buffer ngay để giảm memory
            self.video_frames_by_category[category] = []
            self.video_frame_timestamps_by_category[category] = []
            self.video_frame_count_by_category[category] = 0

            # Cập nhật progress trước khi lưu
            self.progress_updated.emit(50, f"Đang lưu batch video {category} ({len(frames)} frames)...")

            # Lưu bất đồng bộ
            self._save_video_async(str(video_path), frames, final_fps, category)

            # Cập nhật progress hoàn thành
            self.progress_updated.emit(100, f"Đã lưu xong batch video {category}")

        except Exception as e:
            print(f"❌ Error saving video batch async: {e}")
            self.progress_updated.emit(0, f"Lỗi khi lưu batch video {category}: {str(e)}")

    def _capture_frame(self):
        """Capture frame từ nguồn đã chọn - MỞ RỘNG HỖ TRỢ WEB"""
        try:
            if self.collection_mode == 'camera':
                ret, frame = self.camera.read()
                return frame if ret else None

            elif self.collection_mode == 'video':
                # CRITICAL: Enhanced synchronization for video reading
                if hasattr(self, 'video_pause_flag') and hasattr(self, 'video_seeking'):
                    # Wait for seek operation to complete with timeout
                    max_wait_time = 0.5  # Maximum 500ms wait
                    wait_start = time.time()

                    while (not self.video_pause_flag.is_set() or self.video_seeking) and \
                            (time.time() - wait_start) < max_wait_time:
                        time.sleep(0.001)  # Small sleep to avoid busy waiting

                    # If still seeking after timeout, force resume
                    if not self.video_pause_flag.is_set() or self.video_seeking:
                        print("⚠️ Seek timeout detected, forcing resume")
                        self.video_seeking = False
                        self.video_pause_flag.set()

                # Additional safety: check if video capture is ready
                if hasattr(self, 'video_capture') and self.video_capture.isOpened():
                    try:
                        ret, frame = self.video_capture.read()
                        if ret and frame is not None:
                            # NOTE: Frame position signal sẽ được emit trong run loop chính
                            # sau khi frame được xử lý, để đảm bảo timing chính xác
                            return frame
                        else:
                            print("⚠️ Video frame read failed")
                            return None
                    except Exception as e:
                        print(f"⚠️ Video capture error: {e}")
                        return None
                else:
                    print("⚠️ Video capture not ready")
                    return None

            elif self.collection_mode == 'screen':
                if PYAUTOGUI_AVAILABLE:
                    # Capture screen region
                    x = self.config.get('capture_x', 0)
                    y = self.config.get('capture_y', 0)
                    width = self.config.get('capture_width', 800)
                    height = self.config.get('capture_height', 600)

                    screenshot = pyautogui.screenshot(region=(x, y, width, height))
                    frame = np.array(screenshot)
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    return frame
                else:
                    # Create dummy frame if pyautogui not available
                    frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
                    return frame

            elif self.collection_mode == 'web':
                # NEW: Capture frame from web video - VỚI SAFETY CHECK
                if self.web_capture:
                    try:
                        frame = self.web_capture.capture_frame()
                        return frame
                    except Exception as e:
                        print(f"⚠️ Web capture error: {e}")
                        # Fallback to placeholder
                        frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
                        cv2.putText(frame, "Web Capture Failed", (50, 280),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        cv2.putText(frame, f"Error: {str(e)[:30]}", (50, 320),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                        return frame
                else:
                    # Create placeholder frame for web mode
                    frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
                    cv2.putText(frame, "Web Video Not Available", (50, 300),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    return frame

            # NEW: Perform real-time detection if visualization is enabled
            if self.enable_recognition_visualization and frame is not None and self.model:
                try:
                    self._current_detections = self._perform_realtime_detection(frame)
                    print(f"🔍 Real-time detection: {len(self._current_detections)} objects found")

                    # Vẽ detections lên frame nếu bật Show Detection và KHÔNG ở chế độ Auto Split
                    if hasattr(self, 'show_detections') and self.show_detections and not getattr(self,
                                                                                                 'auto_split_enabled',
                                                                                                 False):
                        frame = self._draw_detections_on_frame(frame, self._current_detections)
                        print(f"🎨 Drew {len(self._current_detections)} detections on frame")

                except Exception as e:
                    print(f"❌ Detection error: {e}")
                    self._current_detections = []
            else:
                self._current_detections = []

            return None

        except Exception as e:
            print(f"Capture error: {e}")
            return None

    def _perform_realtime_detection(self, frame):
        """Thực hiện detection thời gian thực trên frame với error handling tốt hơn"""
        try:
            # Kiểm tra model tồn tại và hợp lệ
            if not self.model:
                return []
            
            # Kiểm tra frame hợp lệ
            if frame is None or frame.size == 0:
                return []

            # Perform YOLO detection với error handling tốt hơn
            try:
                results = self.model(frame, conf=self.confidence)  # Use configurable confidence
            except AttributeError as attr_err:
                # Model không có method __call__ hoặc không hợp lệ
                print(f"⚠️ Model không hợp lệ (không có method __call__): {attr_err}")
                return []
            except Exception as model_err:
                # Lỗi khi gọi model (có thể do model chưa load xong hoặc lỗi khác)
                print(f"⚠️ Error calling model: {model_err}")
                return []

            detections = []
            try:
                for result in results:
                    # Kiểm tra result có thuộc tính boxes không
                    if not hasattr(result, 'boxes'):
                        continue
                    
                    boxes = result.boxes.xyxy.tolist()
                    classes = result.boxes.cls.tolist()
                    names = result.names
                    confidences = result.boxes.conf.tolist()

                    for box, cls, conf in zip(boxes, classes, confidences):
                        name = names[int(cls)].lower()
                        detection_info = {
                            'name': name,
                            'confidence': conf,
                            'bbox': box,
                            'class_id': int(cls)
                        }
                        detections.append(detection_info)
            except Exception as parse_err:
                print(f"⚠️ Error parsing detection results: {parse_err}")
                return []

            return detections

        except Exception as e:
            print(f"❌ Real-time detection error: {e}")
            import traceback
            # Chỉ log traceback cho lỗi không mong đợi
            if "model" not in str(e).lower() and "attribute" not in str(e).lower():
                traceback.print_exc()
            return []

    def _draw_detections_on_frame(self, frame, detections):
        """Vẽ detections lên frame thời gian thực - ENHANCED REAL-TIME VISUALIZATION"""
        try:
            if not detections or not self.show_detections:
                return frame

            for det in detections:
                name = det.get('name', 'unknown')
                confidence = det.get('confidence', 0.0)
                bbox = det.get('bbox', [0, 0, 0, 0])

                # Đảm bảo tọa độ hợp lệ
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

                # Đảm bảo tọa độ trong phạm vi frame
                h, w = frame.shape[:2]
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w - 1))
                y2 = max(0, min(y2, h - 1))

                # Màu sắc dựa trên confidence
                if confidence >= 0.8:
                    color = (0, 255, 0)  # Xanh lá - cao confidence
                    thickness = 3
                elif confidence >= 0.6:
                    color = (0, 255, 255)  # Vàng - trung bình
                    thickness = 2
                else:
                    color = (0, 165, 255)  # Cam - thấp
                    thickness = 1

                # Vẽ bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

                # Vẽ background cho text
                label = f"{name}: {confidence:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7
                font_thickness = 2

                # Tính kích thước text
                (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)

                # Vẽ background cho text
                cv2.rectangle(frame, (x1, y1 - text_h - 10),
                              (x1 + text_w, y1), color, -1)

                # Vẽ text
                cv2.putText(frame, label, (x1, y1 - 5),
                            font, font_scale, (255, 255, 255), font_thickness)

            return frame

        except Exception as e:
            print(f"❌ Error drawing detections: {e}")
            return frame

    def _preprocess_frame(self, frame):
        """Áp dụng các kỹ thuật tiền xử lý"""
        try:
            # Đọc preprocessing_enabled từ config mỗi lần để hỗ trợ real-time update
            preprocessing_enabled = self.config.get('preprocessing_enabled', self.preprocessing_enabled)
            # Cập nhật thuộc tính để đồng bộ
            self.preprocessing_enabled = preprocessing_enabled
            if not preprocessing_enabled:
                return frame

            processed = frame.copy()

            # Get data collection method from config
            data_method = self.config.get('data_collection_method', 'opencv')

            # Set target dimensions based on aspect ratio (NOT forced scaling)
            target_width = self.config.get('target_width', 800)
            target_height = self.config.get('target_height', 533)

            # # Ensure dimensions are valid and even for better processing
            # new_w = max(2, target_width)
            # new_h = max(2, target_height)
            # if new_w % 2 != 0:
            #     new_w += 1
            # if new_h % 2 != 0:
            #     new_h += 1

            h, w = processed.shape[:2]

            # Debug info
            print(f"🔧 Preprocessing: {w}x{h}")

            # # CHỈ RESIZE NẾU CẦN THIẾT - giữ nguyên kích thước gốc nếu có thể
            # # LOẠI BỎ phần resize cố định cho OpenCV/YOLO modes
            # if w != new_w or h != new_h:
            #     # Tính tỷ lệ scale để giữ nguyên tỷ lệ khung hình
            #     scale_x = new_w / w
            #     scale_y = new_h / h
            #
            #     if self.config.get('maintain_aspect_ratio', True):
            #         scale = min(scale_x, scale_y)  # Giữ tỷ lệ
            #         new_width = int(w * scale)
            #         new_height = int(h * scale)
            #     else:
            #         new_width = new_w
            #         new_height = new_h
            #
            #     # Đảm bảo kích thước chẵn
            #     if new_width % 2 != 0:
            #         new_width += 1
            #     if new_height % 2 != 0:
            #         new_height += 1
            #
            #     # Resize với chất lượng cao
            #     processed = cv2.resize(processed, (new_width, new_height),
            #                            interpolation=cv2.INTER_LANCZOS4)

            # Apply color space conversion
            color_conv = self.config.get('color_conversion', 'BGR to Gray: cv2.COLOR_BGR2GRAY')
            if color_conv != "None (Keep Original BGR)":
                if "BGR to Gray" in color_conv:
                    processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
                    # Convert back to BGR for consistency in display
                    processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
                elif "BGR to RGB" in color_conv:
                    processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
                    # Convert back to BGR for consistency in OpenCV processing
                    processed = cv2.cvtColor(processed, cv2.COLOR_RGB2BGR)
                elif "BGR to HSV" in color_conv:
                    processed = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV)

            # NEW: Apply custom Canny edge detection if enabled
            if self.config.get('use_custom_canny', False):
                canny_low = self.config.get('canny_low_threshold', 119)
                canny_high = self.config.get('canny_high_threshold', 250)

                # Convert to grayscale for Canny if needed
                if len(processed.shape) == 3:
                    gray_for_canny = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
                else:
                    gray_for_canny = processed

                edges = cv2.Canny(gray_for_canny, canny_low, canny_high)
                processed = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

            if data_method == 'opencv':
                # OpenCV mode: Focus on feature detection (ORB/SIFT/SURF)
                # LOẠI BỎ phần resize cố định 320x240

                # Apply feature detection preprocessing
                # 1. Convert to grayscale for feature detection
                gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

                # 2. Apply Gaussian blur for noise reduction (good for feature detection)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)

                # 3. Enhance contrast for better feature detection
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(blurred)

                # 4. Convert back to BGR for consistency
                processed = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

            elif data_method == 'yolo8':
                # YOLOv8 mode: Perform object detection
                if self.model:
                    try:
                        preferred = getattr(self, '_yolo_device_preferred', 'cpu')
                        results = self.model.predict(processed, device=preferred, verbose=False)
                        if results and len(results) > 0:
                            processed = results[0].plot()  # Vẽ detections lên frame
                    except Exception as infer_err:
                        # Fallback sang CPU nếu lỗi khi chạy GPU
                        try:
                            with open('log.txt', 'a', encoding='utf-8') as f:
                                import traceback
                                f.write(f"[YOLOPredictError] {infer_err}\n{traceback.format_exc()}\n")
                        except:
                            pass
                        try:
                            results = self.model.predict(processed, device='cpu', verbose=False)
                            self._yolo_device_preferred = 'cpu'
                            if results and len(results) > 0:
                                processed = results[0].plot()
                            self.logger.warning("⚠️ YOLO predict fell back to CPU after GPU error")
                        except Exception as cpu_err:
                            try:
                                with open('log.txt', 'a', encoding='utf-8') as f:
                                    import traceback
                                    f.write(f"[YOLOPredictCPUError] {cpu_err}\n{traceback.format_exc()}\n")
                            except:
                                pass
                            print(f"❌ YOLO predict CPU error: {cpu_err}")
                # KHÔNG ghi đè với enhanced frame nữa!

                # Apply edge detection if enabled (helps with feature detection)
                if self.config.get('use_canny_edge', False):
                    gray_for_edge = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
                    edges = cv2.Canny(gray_for_edge, 50, 150)
                    processed = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

            elif data_method == 'yolo8':
                # Yolo8 mode: Use configurable aspect ratio settings
                # LOẠI BỎ phần resize cố định 224x224

                # For Yolo8, apply standard preprocessing
                if self.config.get('use_hsv_thresholding', False):
                    hsv = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV)
                    lower = np.array([self.config.get('hsv_lower_h', 0),
                                      self.config.get('hsv_lower_s', 50),
                                      self.config.get('hsv_lower_v', 50)])
                    upper = np.array([self.config.get('hsv_upper_h', 180),
                                      self.config.get('hsv_upper_s', 255),
                                      self.config.get('hsv_upper_v', 255)])
                    mask = cv2.inRange(hsv, lower, upper)
                    processed = cv2.bitwise_and(processed, processed, mask=mask)

                # YOLO Object Detection
                if self.yolo_model and self.config.get('use_yolo_detection', False):
                    try:
                        preferred = getattr(self, '_yolo_device_preferred', 'cpu')
                        results = self.yolo_model.predict(processed, device=preferred, verbose=False)
                        annotated = results[0].plot()
                        processed = annotated
                    except Exception as infer_err:
                        try:
                            with open('log.txt', 'a', encoding='utf-8') as f:
                                import traceback
                                f.write(f"[YOLOPredictError] {infer_err}\n{traceback.format_exc()}\n")
                        except:
                            pass
                        try:
                            results = self.yolo_model.predict(processed, device='cpu', verbose=False)
                            self._yolo_device_preferred = 'cpu'
                            annotated = results[0].plot()
                            processed = annotated
                            self.logger.warning("⚠️ YOLO predict fell back to CPU after GPU error")
                        except Exception as cpu_err:
                            try:
                                with open('log.txt', 'a', encoding='utf-8') as f:
                                    import traceback
                                    f.write(f"[YOLOPredictCPUError] {cpu_err}\n{traceback.format_exc()}\n")
                            except:
                                pass
                            print(f"❌ YOLO predict CPU error: {cpu_err}")
            else:
                # Unknown data method - fall back to basic processing
                print(f"⚠️ Unknown data collection method: {data_method}, using basic OpenCV processing")
                # Keep the resized processed frame as is

            return processed

        except Exception as e:
            print(f"⚠️ Preprocessing error: {e}")
            # Return original frame if preprocessing fails
            return frame

    def _resize_frame_if_needed(self, frame):
        """Resize frame chỉ khi KHÔNG bật preprocessing - FIXED"""
        # Đọc từ config để hỗ trợ real-time update
        preprocessing_enabled = self.config.get('preprocessing_enabled', self.preprocessing_enabled)
        if preprocessing_enabled:
            # KHÔNG resize khi bật preprocessing
            return frame

        # Chỉ resize khi không bật preprocessing
        target_width = self.config.get('target_width', 800)
        target_height = self.config.get('target_height', 533)

        h, w = frame.shape[:2]

        # Tính tỷ lệ scale để giữ nguyên tỷ lệ khung hình
        scale_x = target_width / w
        scale_y = target_height / h

        if self.config.get('maintain_aspect_ratio', True):
            scale = min(scale_x, scale_y)  # Giữ tỷ lệ
            new_width = int(w * scale)
            new_height = int(h * scale)
        else:
            new_width = target_width
            new_height = target_height

        # Đảm bảo kích thước chẵn
        if new_width % 2 != 0:
            new_width += 1
        if new_height % 2 != 0:
            new_height += 1

        # Resize với chất lượng cao
        resized_frame = cv2.resize(frame, (new_width, new_height),
                                   interpolation=cv2.INTER_LANCZOS4)

        print(f"🔧 Resized: {w}x{h} -> {new_width}x{new_height} (preprocessing disabled)")

    def _calculate_fps(self):
        """Tính toán FPS hiện tại"""
        current_time = time.time()
        if len(self.fps_counter) > 0:
            time_diff = current_time - self.fps_counter[-1]
            if time_diff > 0:
                fps = 1.0 / time_diff
                self.fps_counter.append(current_time)
                return min(fps, 60.0)  # Cap at 60 FPS
        self.fps_counter.append(current_time)
        return 30.0  # Default FPS

    def _should_capture_frame(self, current_time):
        """Thông minh quyết định có nên capture frame không"""
        # Nếu Full Frame Recorder được bật, luôn capture tất cả frames
        if self.config.get('full_frame_recorder_enabled', False):
            return True

        # Tính toán dựa trên multiple factors
        elapsed = current_time - self.last_save_time

        # Dynamic interval based on content motion (đơn giản)
        if len(self.frames_buffer) > 1:
            # So sánh frame hiện tại với frame trước để detect motion
            motion_level = self._calculate_motion_level()
            dynamic_interval = max(1.0, min(5.0, 3.0 / (motion_level + 0.1)))
        else:
            dynamic_interval = self.frame_save_interval

        return elapsed >= dynamic_interval

    def _calculate_motion_level(self):
        """Tính toán mức độ chuyển động giữa các frames"""
        if len(self.frames_buffer) < 2:
            return 0.5  # Default medium motion

        try:
            # Lấy 2 frames gần nhất
            frame1 = self.frames_buffer[-2]
            frame2 = self.frames_buffer[-1]

            # Convert to grayscale for motion detection
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

            # Tính absolute difference
            diff = cv2.absdiff(gray1, gray2)
            motion_score = np.mean(diff) / 255.0

            return min(1.0, motion_score * 3.0)  # Scale để nhạy hơn
        except:
            return 0.5

    def _emit_stats(self):
        """Gửi thống kê cập nhật"""
        elapsed_time = time.time() - self.start_time if self.start_time else 0
        stats = {
            'total_frames': self.total_frames_collected,
            'elapsed_time': round(elapsed_time, 2),
            'fps': round(self._calculate_fps(), 2),
            'current_category': self.current_category,
            'buffer_size': len(self.frames_buffer),
            'collection_mode': self.collection_mode,
            'preprocessing': self.preprocessing_enabled,
            'memory_usage_mb': round(psutil.Process().memory_info().rss / 1024 / 1024, 1) if HAS_PSUTIL else 0
        }
        self.stats_updated.emit(stats)

    def set_category(self, category):
        """Thiết lập category hiện tại"""
        self.current_category = category

    def set_preprocessing(self, enabled):
        """Bật/tắt preprocessing"""
        self.preprocessing_enabled = enabled

    def save_dataset(self, output_dir, max_frames_per_category=None):
        """Lưu dataset vào thư mục - hỗ trợ cả image và video"""
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            # Kiểm tra export_type từ config
            export_type = self.config.get('export_type', 'image')

            # Group frames by category
            frames_by_category = defaultdict(list)
            metadata_by_category = defaultdict(list)

            for frame, metadata in zip(self.frames_buffer, self.metadata_buffer):
                category = metadata['category']
                if max_frames_per_category and len(frames_by_category[category]) >= max_frames_per_category:
                    continue
                frames_by_category[category].append(frame)
                metadata_by_category[category].append(metadata)

            total_saved = 0

            if export_type == 'video':
                # Lưu video cho mỗi category - sử dụng FPS thực tế
                # Tính FPS thực tế - ưu tiên FPS gốc nếu checkbox "Keep Original Speed" được bật
                keep_original_speed = self.config.get('keep_original_speed', True)
                original_video_fps = self.config.get('original_video_fps', 0)

                # FIX: Luôn ưu tiên original_video_fps hoặc target_fps thực tế
                # COMMENT: Bỏ qua logic keep_original_speed và video_fps setting
                # if keep_original_speed:
                #     if original_video_fps > 0:
                #         final_fps = original_video_fps
                #     else:
                #         actual_fps = self.config.get('target_fps', 15)
                #         final_fps = actual_fps if actual_fps > 0 else self.config.get('video_fps', 30)
                # else:
                #     # COMMENT: Có thể gây video phát quá nhanh
                #     final_fps = self.config.get('video_fps', 30)

                # FIX: Sử dụng original_video_fps hoặc target_fps (không giảm) để tránh ảnh hưởng từ Save Interval
                if original_video_fps > 0:
                    final_fps = original_video_fps
                    print(f"🎬 Using original video FPS: {final_fps:.2f}")
                else:
                    # Sử dụng target_fps (FPS capture thực tế) - không giảm vì đây là tốc độ thực tế
                    actual_fps = self.config.get('target_fps', 15)
                    final_fps = actual_fps if actual_fps > 0 else 15
                    print(f"🎬 Using target FPS (capture rate): {final_fps:.2f}")

                # NEW: Nếu Full Frame Recorder hoặc keep_original_speed bật, cố gắng tính FPS theo timestamp thực tế từng category
                # Điều này giúp video xuất ra giữ đúng tốc độ phát của nguồn (đặc biệt với web/url)
                category_fps_map = {}
                try:
                    if self.config.get('full_frame_recorder_enabled', False) or keep_original_speed:
                        def _robust_fps_from_timestamps(ts_list):
                            try:
                                if not ts_list or len(ts_list) < 2:
                                    return None
                                diffs = []
                                for i in range(1, len(ts_list)):
                                    dt = ts_list[i] - ts_list[i-1]
                                    if dt > 0:
                                        diffs.append(dt)
                                if not diffs:
                                    return None
                                import statistics
                                median_dt = statistics.median(diffs)
                                if median_dt <= 0:
                                    return None
                                fps_est = 1.0 / median_dt
                                # Snap về các FPS chuẩn nếu gần
                                common = [24000/1001, 24.0, 25.0, 30000/1001, 30.0, 50.0, 60000/1001, 60.0]
                                best = min(common, key=lambda x: abs(x - fps_est))
                                if abs(best - fps_est) / fps_est < 0.005 or abs(best - fps_est) < 0.1:
                                    fps_est = best
                                # Giới hạn an toàn
                                if fps_est < 1.0:
                                    fps_est = 1.0
                                if fps_est > 120.0:
                                    fps_est = 120.0
                                return fps_est
                            except Exception:
                                return None

                        for category, meta_list in metadata_by_category.items():
                            timestamps = [m.get('timestamp') for m in meta_list if isinstance(m.get('timestamp', None), (int, float))]
                            fps_est = _robust_fps_from_timestamps(timestamps)
                            if fps_est is not None:
                                category_fps_map[category] = fps_est
                                print(f"⏱️ Estimated FPS for '{category}' from timestamps (robust): {fps_est:.5f}")
                except Exception as e:
                    print(f"⚠️ Failed to compute per-category FPS from timestamps: {e}")

                for category, frames in frames_by_category.items():
                    if len(frames) == 0:
                        continue

                    category_dir = output_path / category
                    category_dir.mkdir(exist_ok=True)

                    # Tạo tên file video
                    video_filename = f"{category}_dataset.mp4"
                    video_path = category_dir / video_filename

                    # Lưu video với FPS thực tế
                    # Ưu tiên FPS theo timestamps nếu có (khi FFR/keep_original_speed), sau đó đến original_fps, rồi target_fps
                    fps_to_use = category_fps_map.get(category, final_fps)
                    if self.save_video(str(video_path), frames, fps=fps_to_use):
                        total_saved += len(frames)
                        print(f"✅ Video saved: {video_filename} ({len(frames)} frames, {fps_to_use:.2f} FPS)")
                    else:
                        print(f"❌ Failed to save video: {video_filename}")
            else:
                # Lưu hình ảnh như bình thường
                # Lấy image format từ config (mặc định JPG)
                image_format = self.config.get('image_format', 'JPG').upper()
                ext = '.jpg' if image_format == 'JPG' else '.png'

            # Save frames to categories (like Fall-Guys-AI)
            for category, frames in frames_by_category.items():
                category_dir = output_path / category
                category_dir.mkdir(exist_ok=True)

                for i, frame in enumerate(frames):
                    filename = f"{category}_{i:06d}{ext}"
                    filepath = category_dir / filename

                    # Sử dụng tham số chất lượng cho JPG
                    if image_format == 'JPG':
                        cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    else:  # PNG
                        cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                    total_saved += 1

            # Save metadata
            for category, metadata_list in metadata_by_category.items():
                metadata_file = output_path / f"{category}_metadata.json"
                with open(metadata_file, 'w') as f:
                    json.dump(metadata_list, f, indent=2, default=str)

            # Save overall dataset info
            # Tạo bản sao của config và loại bỏ các đối tượng không thể serializable
            serializable_config = self._make_config_serializable(self.config)

            dataset_info = {
                'total_frames': total_saved,
                'categories': list(frames_by_category.keys()),
                'frames_per_category': {cat: len(frames) for cat, frames in frames_by_category.items()},
                'collection_config': serializable_config,  # Sử dụng config đã được làm sạch
                'created_at': datetime.now().isoformat()
            }

            with open(output_path / 'dataset_info.json', 'w') as f:
                json.dump(dataset_info, f, indent=2)

            self.progress_updated.emit(100, f"Saved {total_saved} frames to {len(frames_by_category)} categories")

        except Exception as e:
            print(f"Error saving dataset: {e}")
            self.progress_updated.emit(0, f"Error: {e}")

    def _get_video_resolution(self):
        """Lấy video resolution từ config"""
        resolution = self.config.get('video_resolution', '640x640')

        if resolution == 'Custom':
            width = self.config.get('video_custom_width', 640)
            height = self.config.get('video_custom_height', 640)
            return (width, height)
        elif resolution == '640x640':
            return (640, 640)
        elif resolution == '416x416':
            return (416, 416)
        elif resolution == '720p (1280x720)':
            return (1280, 720)
        elif resolution == '480p (854x480)':
            return (854, 480)
        elif resolution == '360p (640x360)':
            return (640, 360)
        else:
            # Default fallback
            return (640, 640)

    def save_video(self, output_path, frames, fps=None):
        """Lưu video với codec và settings từ config - giữ tỷ lệ khung hình"""
        try:
            if not frames or len(frames) == 0:
                print("❌ No frames to save")
                return False

            # Lấy settings từ config
            video_format = self.config.get('video_format', 'MP4').lower()
            codec = self.config.get('video_codec', 'H.264')
            # FIX: LUÔN ƯU TIÊN FPS GỐC để tránh video phát quá nhanh
            # COMMENT: Bỏ qua video_fps setting (30), chỉ dùng FPS được truyền vào hoặc original_video_fps/target_fps
            original_video_fps = self.config.get('original_video_fps', 0)
            
            if fps is not None and fps > 0:
                video_fps = fps
                # Nếu có original_video_fps và FPS truyền vào khác, cảnh báo
                if original_video_fps > 0 and abs(video_fps - original_video_fps) > 0.1:
                    print(f"⚠️ WARNING: Provided FPS {video_fps:.2f} differs from original {original_video_fps:.2f}")
                print(f"📹 Using provided FPS: {video_fps:.2f}")
            else:
                # Luôn ưu tiên original_video_fps để đảm bảo tốc độ bằng video gốc
                if original_video_fps > 0:
                    video_fps = original_video_fps
                    print(f"📹 Using original video FPS from config: {video_fps:.2f} (ensures same speed as source)")
                else:
                    # Sử dụng target_fps (FPS capture thực tế) - không giảm vì đây là tốc độ thực tế
                    target_fps = self.config.get('target_fps', 15)
                    video_fps = target_fps if target_fps > 0 else 15
                    print(f"📹 Using target FPS (capture rate): {video_fps:.2f} (no original_video_fps available)")

            # THUẬT TOÁN ĐIỀU CHỈNH FPS ĐỂ GIỮ NGUYÊN TỐC ĐỘ PHÁT
            save_interval = self.save_interval
            original_video_fps = self.config.get('original_video_fps', 0)

            # CRITICAL: Nếu có original_video_fps, KHÔNG BAO GIỜ duplicate frame hay override FPS
            # để đảm bảo tốc độ bằng video gốc
            if original_video_fps > 0 and abs(video_fps - original_video_fps) < 0.01:
                print(f"🎯 Using original video FPS {video_fps:.2f} - NO duplication/override to maintain source speed")
                # Không thực hiện điều chỉnh FPS hay duplicate frame
            # Nếu Full Frame Recorder được bật, giữ nguyên FPS và không duplicate frame
            elif self.config.get('full_frame_recorder_enabled', False):
                print(f"🎬 Full Frame Recorder mode: Using original FPS {video_fps:.2f}, no frame duplication")
                # Không thực hiện điều chỉnh FPS hay duplicate frame
            # CHỈ áp dụng duplicate/override khi KHÔNG có original_video_fps và KHÔNG có FPS truyền vào
            elif save_interval > 0 and (fps is None or fps <= 0) and original_video_fps <= 0:
                # save_interval là khoảng thời gian giữa các lần lưu frame (giây)
                # Ví dụ: save_interval = 3.0 nghĩa là lưu 1 frame mỗi 3 giây
                # Nếu chỉ đặt FPS = 1/save_interval (0.33 FPS), video có thể phát quá nhanh do các trình phát không hỗ trợ FPS thấp

                # Cách tiếp cận mới: Giữ FPS hợp lý (10-15 FPS) nhưng duplicate frame để tạo đủ thời lượng
                original_frame_count = len(frames)
                actual_duration_seconds = original_frame_count * save_interval  # Thời gian thực tế của video

                # Chọn FPS đầu ra hợp lý (ít nhất 10 FPS để các trình phát hoạt động tốt)
                target_output_fps = max(10.0, min(15.0, video_fps))
                target_total_frames = int(actual_duration_seconds * target_output_fps)

                print(
                    f"📉 Frame duplication strategy: Original frames: {original_frame_count}, Duration: {actual_duration_seconds}s")
                print(f"📉 Target output: {target_total_frames} frames at {target_output_fps} FPS")

                # Duplicate frames để tạo đủ số frame
                if target_total_frames > original_frame_count and original_frame_count > 0:
                    duplicated_frames = []
                    ratio = target_total_frames / original_frame_count
                    for i in range(target_total_frames):
                        original_frame_index = int(i / ratio)
                        duplicated_frames.append(frames[original_frame_index])

                    frames = duplicated_frames
                    video_fps = target_output_fps
                    print(f"✅ Duplicated to {len(frames)} frames at {video_fps} FPS using smooth ratio.")
                else:
                    # Nếu không cần duplicate, chỉ điều chỉnh FPS
                    video_fps = target_output_fps
                    print(f"✅ Using {len(frames)} frames at {video_fps} FPS")
            else:
                # Có FPS truyền vào hợp lệ → tôn trọng và không duplicate/override
                print(f"🎯 Respecting provided FPS: {video_fps:.2f}, skip duplication/override")

            # Lấy kích thước frame gốc (lấy từ frame đầu tiên)
            original_frame = frames[0]
            original_height, original_width = original_frame.shape[:2]

            # Nếu Full Frame Recorder được bật, giữ nguyên độ phân giải gốc
            if self.config.get('full_frame_recorder_enabled', False):
                width, height = original_width, original_height
                print(f"🎬 Full Frame Recorder mode: Keeping original resolution {width}x{height}")
            else:
                # Lấy resolution từ config, nhưng giữ tỷ lệ khung hình của frame gốc
                resolution_setting = self.config.get('video_resolution', '640x640')
                target_width, target_height = self._get_video_resolution()

                original_aspect = original_width / original_height

                # Tính toán kích thước mới giữ tỷ lệ khung hình
                if resolution_setting == 'Custom':
                    # Nếu là Custom, sử dụng giá trị từ config nhưng vẫn giữ tỷ lệ
                    custom_width = self.config.get('video_custom_width', 640)
                    custom_height = self.config.get('video_custom_height', 640)
                    target_aspect = custom_width / custom_height

                    if abs(original_aspect - target_aspect) > 0.01:  # Nếu tỷ lệ khác nhau
                        # Giữ tỷ lệ gốc, scale theo chiều nhỏ hơn
                        if original_aspect > target_aspect:
                            # Frame gốc rộng hơn, scale theo chiều cao
                            height = custom_height
                            width = int(height * original_aspect)
                        else:
                            # Frame gốc cao hơn, scale theo chiều rộng
                            width = custom_width
                            height = int(width / original_aspect)

                        # Đảm bảo kích thước chẵn (yêu cầu cho video codec)
                        width = width if width % 2 == 0 else width + 1
                        height = height if height % 2 == 0 else height + 1
                    else:
                        width, height = custom_width, custom_height
                else:
                    # Với các preset resolution, giữ tỷ lệ gốc
                    target_aspect = target_width / target_height

                    if abs(original_aspect - target_aspect) > 0.01:  # Nếu tỷ lệ khác nhau
                        # Giữ tỷ lệ gốc, scale theo chiều nhỏ hơn
                        if original_aspect > target_aspect:
                            # Frame gốc rộng hơn, scale theo chiều cao
                            height = target_height
                            width = int(height * original_aspect)
                        else:
                            # Frame gốc cao hơn, scale theo chiều rộng
                            width = target_width
                            height = int(width / original_aspect)

                        # Đảm bảo kích thước chẵn
                        width = width if width % 2 == 0 else width + 1
                        height = height if height % 2 == 0 else height + 1
                    else:
                        width, height = target_width, target_height

            # Resize frames giữ tỷ lệ khung hình
            resized_frames = []
            for frame in frames:
                if frame.shape[1] != width or frame.shape[0] != height:
                    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                    resized_frames.append(resized)
                else:
                    resized_frames.append(frame)

            # Xác định fourcc code - thử nhiều codec để tìm codec hoạt động
            output_path = Path(output_path)
            if output_path.suffix.lower() != '.mp4':
                output_path = output_path.with_suffix('.mp4')

            # Danh sách codec để thử (theo thứ tự ưu tiên)
            codec_list = []
            if codec == 'H.264':
                # Thử các codec H.264 khác nhau
                codec_list = ['mp4v', 'avc1', 'H264', 'X264']
            elif codec == 'MJPEG':
                codec_list = ['MJPG']
            else:
                codec_list = ['mp4v']

            # Thử từng codec cho đến khi tìm được codec hoạt động
            out = None
            working_codec = None
            for codec_name in codec_list:
                try:
                    fourcc = cv2.VideoWriter_fourcc(*codec_name)
                    out = cv2.VideoWriter(str(output_path), fourcc, video_fps, (width, height))
                    if out.isOpened():
                        working_codec = codec_name
                        break
                    else:
                        out.release()
                except Exception as e:
                    print(f"⚠️ Codec {codec_name} failed: {e}")
                    continue

            if out is None or not out.isOpened():
                print(f"❌ Failed to open video writer with any codec: {output_path}")
                if out:
                    out.release()
                return False

            print(f"✅ Using codec: {working_codec}")

            # Ghi frames
            for frame in resized_frames:
                out.write(frame)

            out.release()
            print(
                f"✅ Video saved: {output_path} ({len(frames)} frames, {width}x{height}, {video_fps} FPS, {working_codec})")
            return True

        except Exception as e:
            print(f"❌ Error saving video: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _make_config_serializable(self, config):
        """Chuyển đổi config thành định dạng có thể serializable được"""
        serializable_config = {}

        for key, value in config.items():
            # Bỏ qua các đối tượng không thể serializable
            if self._is_serializable(value):
                serializable_config[key] = value
            else:
                # Thay thế bằng string representation
                serializable_config[key] = f"<non-serializable: {type(value).__name__}>"

        return serializable_config

    def _is_serializable(self, obj):
        """Kiểm tra xem object có thể serializable được không"""
        try:
            json.dumps(obj)
            return True
        except (TypeError, ValueError):
            return False

    def _seek_video_frame(self, target_frame):
        """Thread-safe video frame seeking with enhanced FFmpeg safety"""
        with self.video_seek_lock:
            if not self.video_capture:
                print("⚠️ Cannot seek: video_capture not available")
                return

            total_frames = int(self.video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                print("⚠️ Cannot seek: invalid total frames")
                return

            if not (0 <= target_frame < total_frames):
                print(f"⚠️ Frame {target_frame} out of range [0, {total_frames})")
                return

            try:
                # CRITICAL: Double-locking mechanism for FFmpeg safety
                # First, ensure no frame reading is happening
                self.video_pause_flag.clear()
                self.video_seeking = True

                # Wait for any ongoing frame reads with timeout
                max_wait = 0.1  # 100ms maximum wait
                wait_start = time.time()
                while (time.time() - wait_start) < max_wait:
                    time.sleep(0.005)  # 5ms sleep

                # Add extra safety: disable multi-threading during seek
                cv2.setNumThreads(1)

                # Perform the seek operation with verification
                success = self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

                if success:
                    # Verify the seek was successful
                    actual_frame = int(self.video_capture.get(cv2.CAP_PROP_POS_FRAMES))
                    print(f"Video seeked: requested={target_frame}, actual={actual_frame}")

                    # Emit frame position sau khi seek thành công
                    self.frame_position_changed.emit(actual_frame)

                    # Allow FFmpeg to stabilize with longer delay
                    time.sleep(0.05)  # 50ms for FFmpeg stabilization
                else:
                    print("❌ Video seek operation failed")

            except Exception as e:
                print(f"❌ Video seek error: {e}")
                # Try to recover by re-opening the video capture
                try:
                    if hasattr(self, 'current_video_path'):
                        self.video_capture.release()
                        time.sleep(0.1)  # Wait for cleanup
                        self.video_capture = cv2.VideoCapture(self.current_video_path)
                        self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                        print("🔄 Recovered from seek error by re-opening video")
                except Exception as recovery_error:
                    print(f"❌ Recovery failed: {recovery_error}")
            finally:
                # CRITICAL: Re-enable multi-threading and resume video reading
                cv2.setNumThreads(0)  # Re-enable default multi-threading
                self.video_seeking = False
                self.video_pause_flag.set()

    def _handle_video_seek(self, target_frame):
        """Alias method for _seek_video_frame - maintains backward compatibility"""
        self._seek_video_frame(target_frame)

    def _cleanup(self):
        """Cleanup resources - ENHANCED với auto split cleanup"""
        try:
            # NEW: Finalize auto split nếu đang recording
            if hasattr(self, 'auto_split_recording') and self.auto_split_recording:
                # Đợi split processing hoàn thành (nếu đang xử lý)
                max_wait = 10  # Maximum wait time in seconds
                wait_count = 0
                while self.auto_split_processing and wait_count < max_wait * 10:
                    time.sleep(0.1)
                    wait_count += 1

                # Lưu video buffer còn lại nếu có
                with self.auto_split_lock:
                    if self.auto_split_video_buffer:
                        print("💾 Auto Split: Saving final video buffer...")
                        # Lưu như unknown nếu có frames đủ lớn
                        if len(self.auto_split_video_buffer) >= 10:
                            try:
                                # Tạo tên file final
                                now = datetime.now()
                                day = now.day
                                mon = now.month
                                hour = now.hour
                                minute = now.minute
                                # Tăng counter sau khi xác nhận số frame hợp lệ
                                self.auto_split_counter['unknown'] += 1
                                number = self.auto_split_counter['unknown']
                                filename = f"unknown_{day:02d}.{mon:02d}.{hour:02d}.{minute:02d}_{number:02d}.mp4"
                                output_path = os.path.join(self.auto_split_directory, filename)

                                if len(self.auto_split_frame_timestamps) > 1:
                                    total_time = self.auto_split_frame_timestamps[-1] - \
                                                 self.auto_split_frame_timestamps[0]
                                    fps = len(self.auto_split_frame_timestamps) / total_time if total_time > 0 else 30.0
                                    fps = max(15.0, min(60.0, fps))
                                else:
                                    fps = 30.0

                                height, width = self.auto_split_video_buffer[0].shape[:2]
                                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

                                if out.isOpened():
                                    for frame in self.auto_split_video_buffer:
                                        if frame is not None:
                                            out.write(frame)
                                    out.release()
                                    print(f"✅ Auto Split: Final video saved: {filename}")
                            except Exception as e:
                                print(f"⚠️ Auto Split: Failed to save final video: {e}")
                        else:
                            print(
                                f"⏭️ Auto Split: Skipped final buffer - too few frames ({len(self.auto_split_video_buffer)} < 10)")

                        self.auto_split_video_buffer = []
                        self.auto_split_frame_timestamps = []

                self.auto_split_recording = False
                print("🔄 Auto Split: Cleanup completed")

        except Exception as e:
            print(f"⚠️ Auto Split cleanup error: {e}")

        # Original cleanup code
        try:
            # Dọn dẹp resources
            if self.camera:
                self.camera.release()
            if self.video_capture:
                self.video_capture.release()
            if self.web_capture:
                self.web_capture.cleanup()
        except Exception as e:
            print(f"Cleanup error: {e}")

    def update_confidence(self, confidence_value):
        """Cập nhật confidence score từ spinbox"""
        # Convert from 0-10 scale to 0.0-1.0 scale
        self.confidence = confidence_value / 10.0
        print(f"🔧 Confidence score updated to: {self.confidence:.2f}")

    def stop(self):
        """Dừng collection"""
        self.running = False
        # Lưu tất cả video buffers còn lại
        self._finalize_video_saves()


class WebCapture:
    """Thread-safe web video capture class - COMPLETELY SAFE THREADING"""

    def __init__(self, url, web_view=None):
        self.url = url
        self.frame_buffer = deque(maxlen=2)
        self.web_view = None  # Không lưu trực tiếp web_view để tránh threading issues
        self.is_ready_flag = False
        self.current_frame = None
        self.last_frame_hash = None
        self.web_view_weakref = None  # Sử dụng weak reference nếu cần

        # OPTIMIZATION: Frame rate control
        self.last_capture_time = 0
        self.min_capture_interval = 0.1  #

        # SHARED FRAME BUFFER: Để main thread chia sẻ frame với worker thread
        self._latest_captured_frame = None
        self._frame_lock = threading.Lock()

        # FPS detection properties
        self.original_fps = -1  # Will be detected from video
        self.fps_detected = False
        self.target_width = 800  # Default target size
        self.target_height = 600

        # Không setup web_view trong constructor để tránh threading issues
        # Web view sẽ được quản lý hoàn toàn trong main thread
        self.is_ready_flag = True
        print(f"✅ Thread-safe WebCapture initialized for URL: {self.url}")

    def set_web_view(self, web_view):
        """Thiết lập web view từ main thread - thread-safe"""
        # Chỉ gọi từ main thread
        self.web_view = web_view
        print("🔧 Web view set from main thread (thread-safe)")

        # Try to detect original FPS from video element
        self._detect_video_fps()

    def update_frame_from_main_thread(self, frame):
        """Cập nhật frame mới nhất từ main thread - thread-safe"""
        with self._frame_lock:
            if frame is not None:
                self._latest_captured_frame = frame.copy()
                return True
            return False

    def clear_frame_buffer(self):
        """Xóa frame buffer để tránh frame cũ - thread-safe"""
        with self._frame_lock:
            self._latest_captured_frame = None
            self.current_frame = None
            self.frame_buffer.clear()
        print("🔧 Frame buffer cleared")

    def _detect_video_fps(self):
        """Detect original FPS from video element in web page"""
        try:
            if not self.web_view:
                print("⚠️ No web_view available for FPS detection")
                return

            page = self.web_view.page()
            if not page:
                print("⚠️ No page available for FPS detection")
                return

            def fps_callback(result):
                if result and result.get('hasVideo', False):
                    fps = result.get('fps', 0)
                    if fps > 0:
                        self.original_fps = fps
                        self.fps_detected = True
                        print(f"🎬 Detected video FPS: {fps:.2f}")

                        # CRITICAL: Update config immediately so it's available for video saving
                        if hasattr(self, 'config') and self.config:
                            self.config['original_video_fps'] = fps
                            print(f"✅ Saved original_video_fps to config: {fps:.2f}")

                        # Update the capture interval based on detected FPS
                        self.min_capture_interval = 1.0 / fps
                        print(f"🔧 Updated capture interval to: {self.min_capture_interval:.4f}s")
                    else:
                        print("⚠️ Could not detect video FPS (fps <= 0)")
                else:
                    print("⚠️ No video element found in page for FPS detection")

            # JavaScript to detect video FPS - IMPROVED for accuracy
            js_script = """
            (function() {
                const video = document.querySelector('video');
                if (video) {
                    let fps = 0;
                    // Method 1: Try getVideoPlaybackQuality (most accurate)
                    if (video.getVideoPlaybackQuality && video.currentTime > 0) {
                        const quality = video.getVideoPlaybackQuality();
                        if (quality.totalVideoFrames > 0 && video.currentTime > 0) {
                            fps = quality.totalVideoFrames / video.currentTime;
                        }
                    }
                    // Method 2: Try webkitDecodedFrameCount (Safari/Chrome)
                    if ((fps <= 0 || fps > 120) && video.webkitDecodedFrameCount && video.currentTime > 0) {
                        fps = video.webkitDecodedFrameCount / video.currentTime;
                    }
                    // Method 3: Try to detect from video metadata
                    if ((fps <= 0 || fps > 120) && video.mozDecodedFrames && video.currentTime > 0) {
                        fps = video.mozDecodedFrames / video.currentTime;
                    }
                    // Method 4: Common FPS values for web videos (YouTube, etc.)
                    if (fps <= 0 || fps > 120) {
                        // YouTube typically uses 30fps or 60fps
                        // Try to detect from playback rate or other hints
                        fps = 30; // Safe default for web videos
                    }
                    // Clamp to reasonable range
                    fps = Math.max(1, Math.min(120, Math.round(fps * 100) / 100));
                    
                    return {
                        hasVideo: true,
                        fps: fps,
                        duration: video.duration,
                        currentTime: video.currentTime,
                        readyState: video.readyState,
                        videoWidth: video.videoWidth,
                        videoHeight: video.videoHeight
                    };
                } else {
                    return {
                        hasVideo: false,
                        fps: 0
                    };
                }
            })();
            """
            page.runJavaScript(js_script, fps_callback)

        except Exception as e:
            print(f"⚠️ FPS detection error: {e}")
            self.original_fps = 30  # Default fallback
            self.fps_detected = True

    def get_original_fps(self):
        """Get the detected original FPS"""
        return self.original_fps if self.fps_detected else 30  # Default to 30 if not detected

    def _capture_screenshot(self):
        """On-demand screenshot capture - REAL FRAME CAPTURE"""
        try:
            # Safety check: không có web_view thì return placeholder
            if not hasattr(self, 'web_view') or not self.web_view:
                print("⚠️ No web_view available, using placeholder")
                self.current_frame = self._create_placeholder_frame("Web View Not Available")
                return True

            # MAIN THREAD FRAME CAPTURE: Sử dụng shared buffer để lấy frame từ main thread
            if hasattr(self, '_latest_captured_frame') and self._latest_captured_frame is not None:
                # Có frame mới nhất từ main thread
                self.current_frame = self._latest_captured_frame.copy()
                h, w, ch = self.current_frame.shape
                print(f"✅ CV2 conversion successful: ({h}, {w}, {ch})")
                return True
            else:
                # Chưa có frame từ main thread, tạo placeholder với thông báo khác
                self.current_frame = self._create_placeholder_frame("Waiting for Frame Capture")
                return True

        except Exception as e:
            print(f"⚠️ Frame capture error: {e}")
            self.current_frame = self._create_error_frame(f"Capture failed: {e}")
            return True

    def _convert_pixmap_to_frame(self, pixmap):
        """Convert QPixmap to numpy array - FIXED với size validation"""
        try:
            qimage = pixmap.toImage().convertToFormat(QImage.Format_RGB888)
            width = qimage.width()
            height = qimage.height()

            ptr = qimage.constBits()
            if ptr:
                # SAFE CONVERSION với size validation
                img_bytes = bytes(ptr)
                expected_size = width * height * 3
                actual_size = len(img_bytes)

                if actual_size >= expected_size:
                    arr = np.frombuffer(img_bytes[:expected_size], np.uint8).reshape((height, width, 3))
                    # Convert RGB to BGR for OpenCV
                    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                else:
                    raise ValueError(f"Insufficient buffer size: {actual_size} < {expected_size}")
            else:
                raise ValueError("QImage constBits() failed")

        except Exception as e:
            print(f"⚠️ Pixmap conversion error: {e}")
            return self._create_error_frame(f"Conversion failed: {e}")

    def _on_ssl_check(self, loaded):
        """Check SSL status và page load"""
        try:
            if loaded:
                print("✅ Page loaded successfully")

                # Try to get page content info
                try:
                    page = self.web_view.page()

                    def get_content_info(result):
                        if result:
                            print(f"📄 Content size: {result.get('width', 0)}x{result.get('height', 0)}")
                            print(f"🎬 Content type: {result.get('type', 'unknown')}")

                    js_script = """
                    (function() {
                        return {
                            width: Math.min(document.body.scrollWidth, window.innerWidth),
                            height: Math.min(document.body.scrollHeight, window.innerHeight),
                            type: document.querySelector('video') ? 'video' : 'html',
                            hasVideo: !!document.querySelector('video'),
                            title: document.title
                        };
                    })();
                    """
                    page.runJavaScript(js_script, get_content_info)
                except Exception as e:
                    print(f"⚠️ Content analysis error: {e}")
            else:
                print("❌ Page load failed - SSL or network error")

                # Force create error frame để indicate failure
                self.current_frame = self._create_error_frame("SSL/Network Error - Cannot load website")

        except Exception as e:
            print(f"SSL check error: {e}")

    def capture_frame(self):
        """Capture current frame với rate limiting"""
        try:
            current_time = time.time()

            # OPTIMIZATION: Kiểm tra rate limiting
            if current_time - self.last_capture_time < self.min_capture_interval:
                # Trả về frame hiện tại nếu chưa đến thời gian capture mới
                return self.current_frame if self.current_frame is not None else self._create_placeholder_frame(
                    "Waiting...")

            # Thực hiện safe capture
            success = self._capture_screenshot()
            if success and self.current_frame is not None:
                # FIX: Đảm bảo frame có kích thước ổn định
                h, w = self.current_frame.shape[:2]

                # Nếu kích thước không ổn định, sửa lại
                if h <= 10 or w <= 10:
                    print(f"⚠️ Invalid frame size: {w}x{h}, using placeholder")
                    self.current_frame = self._create_placeholder_frame("Frame Size Issue")

                self.last_capture_time = current_time
                return self.current_frame

            # Fallback
            return self._create_placeholder_frame("Web Video")

        except Exception as e:
            print(f"Web capture frame error: {e}")
            return self._create_error_frame(str(e))

    def _create_placeholder_frame(self, message="Web Video Active"):
        """Tạo frame placeholder"""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Thêm gradient background
        for i in range(480):
            color = int(50 + (i / 480) * 50)
            frame[i, :] = [color, color, color]

        # Thêm thông tin
        cv2.putText(frame, message, (120, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if self.url:
            display_url = self.url[:40] + "..." if len(self.url) > 40 else self.url
            cv2.putText(frame, f"URL: {display_url}", (50, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Thêm hướng dẫn
        cv2.putText(frame, "Make sure video is playing in Web Video tab", (30, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, "and this window is visible", (100, 280),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Thêm timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, f"Last update: {timestamp}", (50, 350),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return frame

    def _create_error_frame(self, error_msg):
        """Tạo frame thông báo lỗi"""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "WEB VIDEO CAPTURE", (150, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, "Please check Web Video tab", (100, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Error: {error_msg[:50]}", (50, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return frame

    def is_ready(self):
        """Check if web capture is ready"""
        return self.is_ready_flag

    def cleanup(self):
        """Clean up web resources - NO QTIMER TO STOP"""
        self.is_ready_flag = False
        # QTimer đã được loại bỏ khỏi WebCapture để tránh threading issues


# THÊM CLASS REGION_SELECTOR VÀO CUỐI FILE, TRƯỚC PHẦN main()

class RegionOverlay(QWidget):
    """Widget để hiển thị và di chuyển region đã chọn persistent trên WebView"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, False)  # Cho phép tương tác chuột
        self.region_rect = None
        self.parent_original_size = QSize()
        self.is_dragging = False
        self.drag_start_pos = None
        self.drag_region_start = None
        self.parent_widget = None  # Reference đến WebVideoWidget
        self.setCursor(Qt.SizeAllCursor)  # Con trỏ di chuyển
        self.hide()

    def set_region(self, x, y, width, height):
        """Set region để hiển thị (tọa độ LOCAL theo web_view) - IMPROVED"""
        self.region_rect = (x, y, width, height)

        # Lưu kích thước parent khi region được set
        if self.parent():
            self.parent_original_size = self.parent().size()

        # Geometry relative to parent (web_view)
        self.setGeometry(x - 2, y - 2, width + 4, height + 4)
        self.show()
        self.update()

    def paintEvent(self, event):
        if not self.region_rect:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Viền đỏ + viền trắng đứt đoạn
        _, _, width, height = self.region_rect
        painter.setPen(QPen(QColor(255, 50, 50, 255), 3, Qt.SolidLine))
        painter.drawRect(2, 2, width, height)
        painter.setPen(QPen(Qt.white, 1, Qt.DashLine))
        painter.drawRect(4, 4, width - 4, height - 4)

        # Vẽ icon di chuyển ở góc trên bên trái
        self._draw_move_handle(painter, 10, 10)

    def _draw_move_handle(self, painter, x, y):
        """Vẽ icon di chuyển"""
        handle_size = 16
        painter.setPen(QPen(QColor(0, 255, 0), 2))

        # Vẽ 4 đường chéo tạo thành hình di chuyển
        for i in range(4):
            offset = i * 4
            painter.drawLine(x + offset, y + 2, x + offset, y + handle_size - 2)
            painter.drawLine(x + 2, y + offset, x + handle_size - 2, y + offset)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.is_dragging = True
            self.drag_start_pos = event.globalPosition().toPoint()
            if self.region_rect:
                x, y, width, height = self.region_rect
                self.drag_region_start = (x, y)
            event.accept()

    def mouseMoveEvent(self, event):
        if self.is_dragging and self.drag_start_pos and self.drag_region_start:
            current_pos = event.globalPosition().toPoint()
            delta_x = current_pos.x() - self.drag_start_pos.x()
            delta_y = current_pos.y() - self.drag_start_pos.y()

            # Tính vị trí mới
            new_x = self.drag_region_start[0] + delta_x
            new_y = self.drag_region_start[1] + delta_y

            # Giới hạn trong phạm vi parent
            if self.parent():
                parent_rect = self.parent().rect()
                x, y, width, height = self.region_rect

                new_x = max(0, min(new_x, parent_rect.width() - width))
                new_y = max(0, min(new_y, parent_rect.height() - height))

            # Cập nhật region
            self.region_rect = (new_x, new_y, width, height)
            self.setGeometry(new_x - 2, new_y - 2, width + 4, height + 4)
            self.update()

            # Thông báo cập nhật region - sử dụng parent_widget nếu có
            target_widget = self.parent_widget if self.parent_widget else self.parent()
            if target_widget and hasattr(target_widget, 'update_region_position'):
                target_widget.update_region_position(new_x, new_y, width, height)

            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.is_dragging:
            self.is_dragging = False
            self.drag_start_pos = None
            self.drag_region_start = None

        # Thông báo hoàn thành di chuyển - sử dụng parent_widget nếu có
        if self.region_rect:
            target_widget = self.parent_widget if self.parent_widget else self.parent()
            if target_widget and hasattr(target_widget, 'region_move_completed'):
                x, y, width, height = self.region_rect
                target_widget.region_move_completed(x, y, width, height)

        event.accept()

    def _draw_corners(self, painter, rect, length):
        """Vẽ góc vuông cho region"""
        x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()

        # Góc trên bên trái
        painter.drawLine(x, y, x + length, y)
        painter.drawLine(x, y, x, y + length)

        # Góc trên bên phải
        painter.drawLine(x + w, y, x + w - length, y)
        painter.drawLine(x + w, y, x + w, y + length)

        # Góc dưới bên trái
        painter.drawLine(x, y + h, x + length, y + h)
        painter.drawLine(x, y + h, x, y + h - length)

        # Góc dưới bên phải
        painter.drawLine(x + w, y + h, x + w - length, y + h)
        painter.drawLine(x + w, y + h, x + w, y + h - length)

    def resizeEvent(self, event):
        """Cập nhật region khi parent resize - IMPROVED VERSION"""
        if (self.region_rect and self.parent() and
                hasattr(self, 'parent_original_size') and
                self.parent_original_size.isValid()):
            x, y, width, height = self.region_rect

            # Lấy kích thước HIỆN TẠI và GỐC của parent
            current_parent_size = self.parent().size()
            original_parent_size = self.parent_original_size

            # Tính tỷ lệ scale
            scale_x = current_parent_size.width() / original_parent_size.width()
            scale_y = current_parent_size.height() / original_parent_size.height()

            # Áp dụng tỷ lệ cho region
            new_x = int(x * scale_x)
            new_y = int(y * scale_y)
            new_width = int(width * scale_x)
            new_height = int(height * scale_y)

            # Clamp để đảm bảo region không vượt ra ngoài parent
            new_x = max(0, min(new_x, current_parent_size.width() - new_width))
            new_y = max(0, min(new_y, current_parent_size.height() - new_height))
            new_width = min(new_width, current_parent_size.width() - new_x)
            new_height = min(new_height, current_parent_size.height() - new_y)

            # Cập nhật region_rect
            self.region_rect = (new_x, new_y, new_width, new_height)

            # Cập nhật geometry của overlay
            self.setGeometry(new_x - 2, new_y - 2, new_width + 4, new_height + 4)
            self.update()

        super().resizeEvent(event)


class RegionSelector(QWidget):
    """Widget cho phép chọn vùng capture - NON-MODAL, AUTO-CLOSE"""

    region_selected = Signal(tuple)  # (x, y, width, height)
    region_updated = Signal(tuple)  # Signal để cập nhật real-time
    region_completed = Signal(tuple)  # Signal mới khi hoàn thành (tự động đóng)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Không dùng Qt.Tool để tránh tách ra ngoài tab
        self.setWindowFlags(Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.CrossCursor)

        # Nếu có parent (web_view) thì phủ đúng vùng web_view
        if parent is not None:
            self.setGeometry(parent.rect())
        else:
            # fallback (hiếm khi dùng)
            screen_geometry = QApplication.primaryScreen().geometry()
            self.setGeometry(screen_geometry)

        self.start_point = None
        self.end_point = None
        self.is_drawing = False
        self.overlay_opacity = 0.3
        self.current_rect = None

        # Thêm label để hiển thị thông tin
        self.info_label = QLabel(self)
        self.info_label.setStyleSheet("""
            QLabel {
                background-color: rgba(0, 0, 0, 180);
                color: white;
                padding: 8px 12px;
                border-radius: 5px;
                font-weight: bold;
                font-size: 12px;
                border: 1px solid rgba(255, 255, 255, 100);
            }
        """)
        self.info_label.hide()

        # Thêm hướng dẫn
        self.instruction_label = QLabel("Kéo để chọn vùng capture", self)
        self.instruction_label.setStyleSheet("""
            QLabel {
                background-color: rgba(0, 0, 0, 180);
                color: #00ff00;
                padding: 10px 15px;
                border-radius: 5px;
                font-weight: bold;
                font-size: 11px;
                border: 2px solid rgba(0, 255, 0, 100);
            }
        """)
        self.instruction_label.move(20, 20)
        self.instruction_label.show()

    def paintEvent(self, event):
        """Vẽ overlay và vùng chọn - IMPROVED WITH PERSISTENT BORDER"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Vẽ overlay mờ
        painter.fillRect(self.rect(), QColor(0, 0, 0, int(255 * self.overlay_opacity)))

        # Vẽ vùng chọn (nếu có)
        if self.start_point and self.end_point:
            rect = QRect(self.start_point, self.end_point).normalized()
            self.current_rect = rect  # Lưu hình chữ nhật hiện tại

            # Clear vùng bên trong (tạo hiệu ứng "cửa sổ")
            painter.setCompositionMode(QPainter.CompositionMode_Clear)
            painter.fillRect(rect, Qt.transparent)
            painter.setCompositionMode(QPainter.CompositionMode_SourceOver)

            # Vẽ border với hiệu ứng nổi bật
            border_color = QColor(255, 50, 50)

            # Vẽ đường viền chính
            painter.setPen(QPen(border_color, 3, Qt.SolidLine))
            painter.drawRect(rect)

            # Vẽ đường viền bên trong với màu trắng
            painter.setPen(QPen(Qt.white, 1, Qt.DashLine))
            painter.drawRect(rect.adjusted(2, 2, -2, -2))

            # Vẽ góc để dễ căn chỉnh
            corner_length = 20
            self._draw_corners(painter, rect, corner_length)

            # Vẽ đường chéo để dễ định vị
            painter.setPen(QPen(QColor(255, 255, 255, 150), 1, Qt.DotLine))
            painter.drawLine(rect.topLeft(), rect.bottomRight())
            painter.drawLine(rect.topRight(), rect.bottomLeft())

            # Cập nhật thông tin kích thước
            info_text = f"Kích thước: {rect.width()} x {rect.height()}\nVị trí: ({rect.x()}, {rect.y()})"
            self.info_label.setText(info_text)
            self.info_label.adjustSize()

            # Đặt label ở góc trên bên trái của vùng chọn
            label_pos = rect.topLeft() + QPoint(5, -self.info_label.height() - 5)
            # Đảm bảo label không ra ngoài màn hình
            if label_pos.y() < 0:
                label_pos = rect.bottomLeft() + QPoint(5, 5)
            self.info_label.move(label_pos)
            self.info_label.show()

    def _draw_corners(self, painter, rect, length):
        """Vẽ các góc của hình chữ nhật"""
        corner_color = QColor(0, 255, 0)
        painter.setPen(QPen(corner_color, 2, Qt.SolidLine))

        # Góc trên trái
        painter.drawLine(rect.topLeft(), rect.topLeft() + QPoint(length, 0))
        painter.drawLine(rect.topLeft(), rect.topLeft() + QPoint(0, length))

        # Góc trên phải
        painter.drawLine(rect.topRight(), rect.topRight() + QPoint(-length, 0))
        painter.drawLine(rect.topRight(), rect.topRight() + QPoint(0, length))

        # Góc dưới trái
        painter.drawLine(rect.bottomLeft(), rect.bottomLeft() + QPoint(length, 0))
        painter.drawLine(rect.bottomLeft(), rect.bottomLeft() + QPoint(0, -length))

        # Góc dưới phải
        painter.drawLine(rect.bottomRight(), rect.bottomRight() + QPoint(-length, 0))
        painter.drawLine(rect.bottomRight(), rect.bottomRight() + QPoint(0, -length))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.start_point = event.position().toPoint()
            self.end_point = event.position().toPoint()
            self.is_drawing = True
            self.info_label.hide()
            self.update()

    def mouseMoveEvent(self, event):
        if self.is_drawing:
            self.end_point = event.position().toPoint()
            self.update()
            # Phát tín hiệu cập nhật real-time
            if self.start_point and self.end_point:
                rect = QRect(self.start_point, self.end_point).normalized()
                if rect.width() > 10 and rect.height() > 10:
                    self.region_updated.emit((rect.x(), rect.y(), rect.width(), rect.height()))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.is_drawing:
            self.end_point = event.position().toPoint()
            self.is_drawing = False

            rect = QRect(self.start_point, self.end_point).normalized()

            # Đảm bảo kích thước tối thiểu
            if rect.width() > 50 and rect.height() > 50:
                print(f"✅ Region selected: {rect.width()}x{rect.height()} at ({rect.x()}, {rect.y()})")
                # Emit signals
                self.region_selected.emit((rect.x(), rect.y(), rect.width(), rect.height()))
                self.region_updated.emit((rect.x(), rect.y(), rect.width(), rect.height()))
                # AUTO-CLOSE: Emit completed signal và tự động đóng
                self.region_completed.emit((rect.x(), rect.y(), rect.width(), rect.height()))
            else:
                self.instruction_label.setText("Region quá nhỏ! Kéo để chọn lại - ESC để hủy")
                self.info_label.hide()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            print("❌ Region selection cancelled")
            self.close()
        elif event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            if self.current_rect and self.current_rect.width() > 50 and self.current_rect.height() > 50:
                self.region_selected.emit((
                    self.current_rect.x(),
                    self.current_rect.y(),
                    self.current_rect.width(),
                    self.current_rect.height()
                ))
                print(f"✅ Region confirmed: {self.current_rect.width()}x{self.current_rect.height()}")
                self.close()
            else:
                self.instruction_label.setText("Vui lòng chọn region hợp lệ trước!")


class DataVisualizationWidget(QWidget):
    """Widget hiển thị visualization của dữ liệu thu thập và region frames"""

    def __init__(self):
        super().__init__()
        self.setup_ui()

        # Cache cho performance optimization - FIXED
        self._cached_pixmap = None
        self._cached_frame_number = -1
        self._last_update_time = 0
        self._last_label_update = 0
        self._force_update = False  # Thêm cờ ép cập nhật
        self._current_region = None  # Track current region

        # Biến cho responsive scaling
        self._last_display_size = QSize()
        self._responsive_mode = True  # Luôn bật chế độ responsive

        # Throttling variables
        self._display_frame_counter = 0
        self._last_display_time = 0

        # NEW: Detection visualization settings
        self.show_detections = False  # Control whether to show detection results (default OFF)
        self._last_detections = []  # Store last detections for display

        # Trạng thái hiện tại
        self.current_frame = None
        self.current_category = "--"
        self.current_frame_number = 0

    def setup_ui(self):
        """Thiết lập UI"""
        layout = QVBoxLayout(self)

        info_layout = QHBoxLayout()
        info_layout.setContentsMargins(0, 5, 0, 5)  # left, top, right, bottom

        # Resolution
        resolution_layout = QHBoxLayout()
        resolution_layout.addWidget(QLabel("Resolution:"))
        self.resolution_label = QLabel("--")
        resolution_layout.addWidget(self.resolution_label)
        info_layout.addLayout(resolution_layout)

        # Thêm separator
        separator1 = QFrame()
        separator1.setFrameShape(QFrame.VLine)
        separator1.setFrameShadow(QFrame.Sunken)
        separator1.setStyleSheet("background-color: #d0d0d0;")
        separator1.setMaximumHeight(20)
        info_layout.addWidget(separator1)

        # Category
        category_layout = QHBoxLayout()
        category_layout.addWidget(QLabel("Category:"))
        self.category_label = QLabel("--")
        category_layout.addWidget(self.category_label)
        info_layout.addLayout(category_layout)

        # Thêm separator
        separator2 = QFrame()
        separator2.setFrameShape(QFrame.VLine)
        separator2.setFrameShadow(QFrame.Sunken)
        separator2.setStyleSheet("background-color: #d0d0d0;")
        separator2.setMaximumHeight(20)
        info_layout.addWidget(separator2)

        # Frame number
        frame_layout = QHBoxLayout()
        frame_layout.addWidget(QLabel("Frame #:"))
        self.frame_label = QLabel("--")
        frame_layout.addWidget(self.frame_label)
        info_layout.addLayout(frame_layout)

        # Thêm stretch để căn trái
        info_layout.addStretch(1)

        layout.addLayout(info_layout)

        # Frame display
        self.frame_display = QLabel()
        self.frame_display.setAlignment(Qt.AlignCenter)
        self.frame_display.setScaledContents(False)
        self.frame_display.setStyleSheet("""
            QLabel {
                background-color: #ffffff;
                border: 1px solid #d0d0d0;
                border-radius: 8px;
                color: #333333;
            }
        """)
        # Wrap in a scroll area to keep 1:1 pixels and allow panning if large
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        container = QWidget()
        c_layout = QVBoxLayout(container)
        c_layout.setContentsMargins(0, 0, 0, 0)
        c_layout.addWidget(self.frame_display, 0, Qt.AlignCenter)
        self.scroll.setWidget(container)
        layout.addWidget(self.scroll, 1)

        # Control buttons
        # Controls
        button_layout = QHBoxLayout()
        self.save_frame_btn = QPushButton("Save Frame")
        self.save_frame_btn.clicked.connect(self.save_current_frame)
        button_layout.addWidget(self.save_frame_btn)

        self.fit_checkbox = QCheckBox("Fit to view")
        self.fit_checkbox.setChecked(False)  # default: 1:1 pixels
        self.fit_checkbox.toggled.connect(self.force_refresh)
        button_layout.addWidget(self.fit_checkbox)

        button_layout.addStretch()
        layout.addLayout(button_layout)

        self.scale_to_fit = False

        # NEW: Setup detection display
        self.setup_detection_display()

        # Trạng thái hiện tại (không được bỏ)
        self.current_frame = None
        self.current_category = "--"
        self.current_frame_number = 0

        # Đếm frame riêng cho luồng region
        self._region_frame_counter = 0

        save_interval_label = QLabel("Lưu frame mỗi (giây):")
        save_interval_label.setToolTip("""Cài đặt khoảng thời gian giữa các frame được lưu:
        • 0.5 giây = Lưu 2 frame mỗi giây
        • 1.0 giây = Lưu 1 frame mỗi giây  
        • 2.0 giây = Lưu 1 frame mỗi 2 giây
        • Tắt checkbox để lưu mọi frame""")

    def force_refresh(self):
        """Ép cập nhật lại display"""
        self._force_update = True
        if self.current_frame is not None:
            self.update_frame(self.current_frame, self.current_category, self.current_frame_number)
        self._force_update = False

    def update_frame(self, frame, category, frame_number, detections=None):
        """Cập nhật hiển thị frame với detection results - ENHANCED FOR REAL-TIME DETECTION"""
        try:
            current_time = time.time()

            # TĂNG throttling để giảm nhấp nháy
            if (hasattr(self, '_last_update_time') and
                    current_time - self._last_update_time < 0.15):  # Tăng lên 150ms
                return

            self._last_update_time = current_time
            self.current_frame = frame.copy()
            self.current_category = category
            self.current_frame_number = frame_number

            # NEW: Handle detections for real-time display
            if detections:
                self._update_detections_display(detections, current_time)

            # SMART LABEL UPDATES: Chỉ update khi cần thiết
            h, w = frame.shape[:2]

            # Resolution và category - update ít thường xuyên hơn
            if (not hasattr(self, '_last_label_update') or
                    current_time - self._last_label_update > 2.0 or  # Tăng lên 2 giây
                    self.current_category != category):
                self.resolution_label.setText(f"{w}x{h}")
                self.category_label.setText(category)
                self._last_label_update = current_time

            # Frame label - update ít hơn nữa
            if frame_number % 10 == 0:  # Tăng từ 5 lên 10
                self.frame_label.setText(str(frame_number))

            # LUÔN scale để fit vùng hiển thị - ELIMINATE FLICKERING
            self._display_responsive_frame(frame)

        except Exception as e:
            print(f"⚠️ Visualization update error: {e}")

    def _update_detections_display(self, detections, current_time):
        """Cập nhật hiển thị detection results thời gian thực"""
        try:
            # Chỉ cập nhật nếu có detections và show_detections is enabled
            if not detections or not self.show_detections:
                if hasattr(self, 'detection_label'):
                    self.detection_label.setText(
                        "No detections" if not self.show_detections else "🎯 Detection Results Ready")
                return

            # Log detections thời gian thực
            detection_text = "🎯 DETECTIONS THỜI GIAN THỰC:\n"
            detection_text += f"⏰ {datetime.now().strftime('%H:%M:%S.%f')[:-3]}\n"
            detection_text += f"📊 {len(detections)} objects detected:\n"

            for i, det in enumerate(detections):
                name = det.get('name', 'unknown')
                confidence = det.get('confidence', 0.0)
                bbox = det.get('bbox', [0, 0, 0, 0])

                # Tạo timestamp unique cho mỗi detection
                det_id = f"{name}_{confidence:.2f}_{bbox[0]:.0f}_{bbox[1]:.0f}"

                detection_text += f"  {i + 1}. {name.upper()}: {confidence:.2f} at {bbox[:2]}\n"

            detection_text += f"🔄 Updated at: {current_time:.3f}\n"
            detection_text += f"👁️ Show Detections: {'ON' if self.show_detections else 'OFF'}\n"

            # Cập nhật detection label
            if hasattr(self, 'detection_label'):
                self.detection_label.setText(detection_text)
                print(
                    f"🔍 DETECTION UPDATE: {len(detections)} objects detected at {datetime.now().strftime('%H:%M:%S.%f')[:-3]}")

                # Log chi tiết từng detection
                for det in detections:
                    name = det.get('name', 'unknown')
                    confidence = det.get('confidence', 0.0)
                    print(f"  📋 {name}: {confidence:.2f} confidence")

        except Exception as e:
            print(f"❌ Error updating detections display: {e}")

    def setup_detection_display(self):
        """Thiết lập khu vực hiển thị detection results"""
        try:
            # Tìm info_layout để thêm detection display
            layout = self.layout()
            if layout and layout.count() > 1:
                info_layout = layout.itemAt(1).layout()  # Second item should be info_layout
                if info_layout:
                    # Thêm separator
                    separator = QFrame()
                    separator.setFrameShape(QFrame.VLine)
                    separator.setFrameShadow(QFrame.Sunken)
                    separator.setStyleSheet("background-color: #d0d0d0;")
                    separator.setMaximumHeight(20)
                    info_layout.addWidget(separator)

                    # Detection results area
                    detection_layout = QVBoxLayout()
                    detection_layout.addWidget(QLabel("🎯 Detection Results:"))

                    self.detection_label = QLabel("No detections")
                    self.detection_label.setStyleSheet("""
                        QLabel {
                            background-color: #2a2a2a;
                            color: #00ff00;
                            border: 1px solid #4CAF50;
                            border-radius: 4px;
                            padding: 5px;
                            font-family: 'Courier New', monospace;
                            font-size: 10px;
                        }
                    """)
                    self.detection_label.setWordWrap(True)
                    detection_layout.addWidget(self.detection_label)

                    info_layout.addLayout(detection_layout)

        except Exception as e:
            print(f"❌ Error setting up detection display: {e}")

    def _display_responsive_frame(self, frame):
        """Hiển thị frame với scaling responsive - FIXED SCALING ISSUE"""
        try:
            if frame is None or frame.size == 0:
                return

            # Convert frame từ BGR sang RGB và tạo QImage an toàn
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                rgb_frame = frame

            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w

            # ULTRA SAFE CONVERSION: Sử dụng copy để tránh memory issues
            q_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            if q_image.isNull():
                print("⚠️ Failed to create QImage from frame")
                return

            # Always copy to ensure QImage owns data
            q_image = q_image.copy()

            # Create pixmap từ QImage
            pixmap = QPixmap.fromImage(q_image)

            # LUÔN SCALE ĐỂ FIT VÙNG HIỂN THỊ 30% - FIXED
            display_size = self.scroll.viewport().size()

            # Đảm bảo kích thước hiển thị hợp lệ
            if display_size.width() <= 10 or display_size.height() <= 10:
                return

            # Tính toán kích thước scaled để fit hoàn toàn vào vùng 30%
            scaled_pixmap = self._scale_pixmap_to_fit_display(pixmap, display_size)

            # Đặt pixmap đã scaled
            self.frame_display.setPixmap(scaled_pixmap)
            self.frame_display.setFixedSize(scaled_pixmap.size())

            # Cập nhật kích thước cuối cùng để tránh resize không cần thiết
            self._last_display_size = display_size

        except Exception as e:
            print(f"⚠️ Responsive display error: {e}")

    def _scale_pixmap_to_fit_display(self, pixmap, target_size):
        """Scale pixmap để fit hoàn toàn vào target size - FIXED CONSTANT SCALING"""
        try:
            pixmap_size = pixmap.size()
            if pixmap_size.width() <= 0 or pixmap_size.height() <= 0:
                return pixmap

            # Tính tỷ lệ scale để vừa hoàn toàn với target size (giữ tỷ lệ khung hình)
            scale_x = target_size.width() / pixmap_size.width()
            scale_y = target_size.height() / pixmap_size.height()
            scale = min(scale_x, scale_y)  # Giữ tỷ lệ khung hình

            # Tính kích thước mới
            new_width = max(2, int(pixmap_size.width() * scale))
            new_height = max(2, int(pixmap_size.height() * scale))

            # Đảm bảo kích thước chẵn
            if new_width % 2 != 0:
                new_width += 1
            if new_height % 2 != 0:
                new_height += 1

            # Sử dụng smooth transformation cho chất lượng tốt
            return pixmap.scaled(new_width, new_height, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        except Exception as e:
            print(f"⚠️ Pixmap scaling error: {e}")
            return pixmap

    def resizeEvent(self, event):
        """Xử lý sự kiện resize để cập nhật lại pixmap - OPTIMIZED"""
        super().resizeEvent(event)

        # Chỉ refresh nếu có frame hiện tại và kích thước thay đổi đáng kể
        if (self.current_frame is not None and
                hasattr(self, '_last_display_size') and
                self._last_display_size.isValid()):

            new_size = self.scroll.viewport().size()
            size_changed = (abs(new_size.width() - self._last_display_size.width()) > 5 or
                            abs(new_size.height() - self._last_display_size.height()) > 5)

            if size_changed:
                self._display_responsive_frame(self.current_frame)

    def _scale_pixmap_with_aspect_ratio(self, pixmap, target_size):
        """Scale pixmap với tỷ lệ khung hình - IMPROVED với better rounding"""
        try:
            pixmap_size = pixmap.size()
            if pixmap_size.width() <= 0 or pixmap_size.height() <= 0:
                return pixmap

            # Tính tỷ lệ scale để vừa với target size
            scale_x = target_size.width() / pixmap_size.width()
            scale_y = target_size.height() / pixmap_size.height()
            scale = min(scale_x, scale_y)  # Giữ tỷ lệ khung hình

            # IMPROVED: Better rounding để tránh artifacts
            new_width = max(2, round(pixmap_size.width() * scale))
            new_height = max(2, round(pixmap_size.height() * scale))

            # Đảm bảo kích thước hợp lệ (chia hết cho 2 để tránh pixel misalignment)
            if new_width % 2 != 0:
                new_width += 1
            if new_height % 2 != 0:
                new_height += 1

            # Sử dụng FastTransformation cho better performance
            return pixmap.scaled(new_width, new_height, Qt.KeepAspectRatio, Qt.FastTransformation)

        except Exception as e:
            print(f"⚠️ Pixmap scaling error: {e}")
            return pixmap

    def resizeEvent(self, event):
        """Xử lý sự kiện resize để cập nhật lại pixmap"""
        super().resizeEvent(event)
        # Force refresh khi resize
        if self.current_frame is not None:
            self._force_update = True
            self._display_responsive_frame(self.current_frame)
            self._force_update = False

    def save_current_frame(self):
        """Lưu frame hiện tại với fallback tên file an toàn"""
        if self.current_frame is None:
            return

        # Tên category và số frame an toàn
        cat = self.current_category if getattr(self, 'current_category', None) else "unknown"
        frame_no = getattr(self, 'current_frame_number', getattr(self, '_cached_frame_number', 0)) or 0

        default_name = f"frame_{cat}_{frame_no:06d}.jpg"
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Frame",
            default_name,
            "JPEG (*.jpg);;PNG (*.png);;All files (*)"
        )
        if filename:
            cv2.imwrite(filename, self.current_frame)

    def update_region_frame(self, frame, region):
        """Cập nhật frame được cắt từ region đã chọn"""
        try:
            self._current_region = region
            x, y, width, height = region

            # Update labels để hiển thị thông tin region
            self.resolution_label.setText(f"{width}x{height} (Region)")
            self.category_label.setText(f"Region: ({x}, {y})")
            self.frame_label.setText("Region Cut")

            # Convert frame từ BGR sang RGB và tạo QImage
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                # Nếu không phải BGR 3-channel, tạo RGB từ grayscale
                if len(frame.shape) == 2:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
                else:
                    rgb_frame = frame

            # Tạo QImage an toàn
            height, width, channels = rgb_frame.shape
            bytes_per_line = channels * width
            qimage = QImage(rgb_frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
            qimage = qimage.copy()  # Tạo copy để tránh memory issues

            # Tạo pixmap và scale để hiển thị
            pixmap = QPixmap.fromImage(qimage)

            # After creating pixmap = QPixmap.fromImage(q_image)

            self.scale_to_fit = getattr(self, 'fit_checkbox', None) and self.fit_checkbox.isChecked()
            if self.scale_to_fit:
                display_size = self.scroll.viewport().size()
                scaled_pixmap = self._scale_pixmap_with_aspect_ratio(pixmap, display_size)
                self.frame_display.setPixmap(scaled_pixmap)
                self.frame_display.setFixedSize(scaled_pixmap.size())
            else:
                # 1:1 pixels, no scaling
                self.frame_display.setPixmap(pixmap)
                self.frame_display.setFixedSize(pixmap.size())

            print(f"✂️ Region frame displayed: {width}x{height}")

        except Exception as e:
            print(f"❌ Failed to update region frame: {e}")

    def clear_region_display(self):
        """Xóa hiển thị region và reset về trạng thái gốc"""
        self._current_region = None

        # Reset labels
        self.resolution_label.setText("--")
        self.category_label.setText("--")
        self.frame_label.setText("--")

        # Clear display
        self.frame_display.clear()

        print("🧹 Region display cleared")


class WebVideoWidget(QWidget):
    """NEW: Widget hiển thị và điều khiển web video"""

    def __init__(self):
        super().__init__()
        self.web_capture = None  # Sẽ được set từ main application
        self.frame_capture_timer = QTimer()
        self.frame_capture_timer.timeout.connect(self._capture_current_frame)
        self.selected_region = None  # (x, y, w, h) LOCAL theo web_view
        self.region_overlay = None
        self.visualization_widget = None  # Sẽ được gán từ MainWindow
        self.setup_ui()

        # Thêm nút di chuyển region
        self.move_region_btn = QPushButton("Move Region")
        self.move_region_btn.clicked.connect(self.enable_region_moving)
        self.move_region_btn.setFixedWidth(100)
        # Thêm nút này vào region_layout sau các nút khác

    def enable_region_moving(self):
        """Kích hoạt chế độ di chuyển region"""
        if self.region_overlay and self.selected_region:
            # Đảm bảo region overlay có thể tương tác
            self.region_overlay.setAttribute(Qt.WA_TransparentForMouseEvents, False)
            self.region_overlay.setCursor(Qt.SizeAllCursor)
            self.status_label.setText("Chế độ di chuyển: Kéo region để di chuyển")
            print("🎯 Chế độ di chuyển region đã kích hoạt")

    def update_region_position(self, x, y, width, height):
        """Cập nhật vị trí region từ overlay"""
        self.selected_region = (x, y, width, height)
        self.region_info_label.setText(f"Vùng: {width}x{height} tại ({x}, {y}) [Đang di chuyển]")

        # Real-time preview khi di chuyển
        QTimer.singleShot(100, lambda: self.cut_and_display_region((x, y, width, height)))

    def region_move_completed(self, x, y, width, height):
        """Xử lý khi hoàn thành di chuyển region"""
        self.selected_region = (x, y, width, height)
        self.region_info_label.setText(f"Vùng: {width}x{height} tại ({x}, {y})")

        # Cập nhật overlay để đảm bảo đồng bộ
        if self.region_overlay:
            self.region_overlay.set_region(x, y, width, height)

        # Cập nhật config nếu cần
        if hasattr(self, 'config'):
            self.config.update({
                'capture_x': x,
                'capture_y': y,
                'capture_width': width,
                'capture_height': height
            })

        print(f"✅ Region đã di chuyển đến: {width}x{height} @ ({x},{y})")

        # Cập nhật preview
        self.cut_and_display_region((x, y, width, height))

    def setup_ui(self):
        """Thiết lập UI cho web video"""
        layout = QVBoxLayout(self)

        # URL input
        url_layout = QHBoxLayout()
        url_layout.addWidget(QLabel("Video URL:"))

        self.url_edit = PyLineEdit(
            text="https://www.youtube.com/watch?v=jE5f8yBFLdc",
            place_holder_text="Nhập URL video",
            height=30,
        )
        url_layout.addWidget(self.url_edit, 1)

        self.load_btn = QPushButton("Load")
        self.load_btn.clicked.connect(self.load_video)
        url_layout.addWidget(self.load_btn)

        layout.addLayout(url_layout)

        # Region selection controls - TẤT CẢ CÙNG 1 HÀNG
        region_layout = QHBoxLayout()

        # Fixed size capture buttons - CÙNG HÀNG VỚI CUSTOM
        region_layout.addWidget(QLabel("Chụp nhanh:"))

        self.capture_320_btn = QPushButton("320×320")
        self.capture_320_btn.clicked.connect(lambda: self.capture_fixed_size(320, 320))
        self.capture_320_btn.setToolTip("Chọn vùng 320x320 pixels")
        self.capture_320_btn.setFixedWidth(70)
        region_layout.addWidget(self.capture_320_btn)

        self.capture_416_btn = QPushButton("416×416")
        self.capture_416_btn.clicked.connect(lambda: self.capture_fixed_size(416, 416))
        self.capture_416_btn.setToolTip("Chọn vùng 416x416 pixels")
        self.capture_416_btn.setFixedWidth(70)
        region_layout.addWidget(self.capture_416_btn)

        self.capture_640_btn = QPushButton("640×640")
        self.capture_640_btn.clicked.connect(lambda: self.capture_fixed_size(640, 640))
        self.capture_640_btn.setToolTip("Chọn vùng 640x640 pixels")
        self.capture_640_btn.setFixedWidth(70)
        region_layout.addWidget(self.capture_640_btn)

        # Custom capture button
        self.select_region_btn = QPushButton("Capture custom")
        self.select_region_btn.clicked.connect(self.show_region_selector)
        self.select_region_btn.setFixedWidth(100)
        region_layout.addWidget(self.select_region_btn)

        # Clear region button
        self.clear_region_btn = QPushButton("Xóa Vùng")
        self.clear_region_btn.clicked.connect(self.clear_region)
        self.clear_region_btn.setEnabled(False)
        self.clear_region_btn.setFixedWidth(80)
        region_layout.addWidget(self.clear_region_btn)

        # THÊM NÚT DI CHUYỂN
        self.move_region_btn = QPushButton("Move Region")
        self.move_region_btn.clicked.connect(self.enable_region_moving)
        self.move_region_btn.setFixedWidth(100)
        self.move_region_btn.setEnabled(False)
        self.move_region_btn.setToolTip("Kích hoạt chế độ di chuyển region bằng cách kéo")
        region_layout.addWidget(self.move_region_btn)

        # Region info label
        self.region_info_label = QLabel("Chưa chọn vùng")
        self.region_info_label.setStyleSheet("QLabel { color: #333333; font-size: 11px; }")
        self.region_info_label.setMinimumWidth(150)
        region_layout.addWidget(self.region_info_label)

        region_layout.addStretch()
        layout.addLayout(region_layout)

        # Web view
        self.web_view = QWebEngineView()
        self.web_view.setMinimumHeight(300)

        # ENABLE IMPORTANT FEATURES cho video websites
        settings = self.web_view.settings()
        # Áp dụng giống hệt cấu hình từ web_panel_solution.py (không dùng WebAttribute)
        settings.setAttribute(QWebEngineSettings.PluginsEnabled, True)
        settings.setAttribute(QWebEngineSettings.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.AutoLoadImages, True)
        settings.setAttribute(QWebEngineSettings.AllowRunningInsecureContent, True)
        settings.setAttribute(QWebEngineSettings.LocalStorageEnabled, True)
        settings.setAttribute(QWebEngineSettings.LocalContentCanAccessRemoteUrls, True)
        settings.setAttribute(QWebEngineSettings.PlaybackRequiresUserGesture, False)  # Auto-play video
        # Mở rộng: giúp hiển thị ổn định hơn và hỗ trợ fullscreen/WebGL
        try:
            settings.setAttribute(QWebEngineSettings.ErrorPageEnabled, True)
        except Exception:
            pass
        try:
            settings.setAttribute(QWebEngineSettings.FullScreenSupportEnabled, True)
        except Exception:
            pass
        try:
            settings.setAttribute(QWebEngineSettings.WebGLEnabled, True)
        except Exception:
            pass

        # Set user agent để support video websites (through profile)
        profile = self.web_view.page().profile()
        profile.setHttpUserAgent(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

        self.web_view.setStyleSheet("""
            QWebEngineView {
                border: 1px solid #d0d0d0;
                border-radius: 8px;
                background-color: #ffffff;
            }
            QWebEngineView:!loaded {
                background-color: #f5f5f5;
            }
        """)

        layout.addWidget(self.web_view, 1)
        # Đảm bảo hiển thị ngay và không bị che bởi layout khác
        self.web_view.setVisible(True)
        try:
            self.web_view.raise_()
        except Exception:
            pass

        # Control buttons
        control_layout = QHBoxLayout()

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.web_view.reload)
        control_layout.addWidget(self.refresh_btn)

        self.back_btn = QPushButton("Back")
        self.back_btn.clicked.connect(self.web_view.back)
        control_layout.addWidget(self.back_btn)

        control_layout.addStretch()
        layout.addLayout(control_layout)

    def load_url(self, url: str):
        """Load một URL"""
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        
        self.web_view.setUrl(QUrl(url))
        print(f"📍 Loading URL: {url}")
    
    @Slot()
    def navigate_to_url(self):
        """Navigate đến URL trong URL bar"""
        url = self.url_bar.text()
        if url:
            self.load_url(url)
    
    @Slot()
    def go_back(self):
        """Quay lại trang trước"""
        if self.web_view.history().canGoBack():
            self.web_view.back()
    
    @Slot()
    def go_forward(self):
        """Tới trang tiếp theo"""
        if self.web_view.history().canGoForward():
            self.web_view.forward()
    
    @Slot()
    def refresh(self):
        """Refresh trang hiện tại"""
        self.web_view.reload()
        print("🔄 Refreshing page...")
    
    @Slot(QUrl)
    def update_url_bar(self, url):
        """Cập nhật URL bar khi URL thay đổi"""
        self.url_bar.setText(url.toString())
        
        # Cập nhật trạng thái nút back/forward
        self.back_btn.setEnabled(self.web_view.history().canGoBack())
        self.forward_btn.setEnabled(self.web_view.history().canGoForward())
    
    @Slot()
    def on_load_started(self):
        """Được gọi khi bắt đầu load trang"""
        self.refresh_btn.setText("⏳ Loading...")
        print("⏳ Page loading started...")
    
    @Slot(bool)
    def on_load_finished(self, success):
        """Được gọi khi load trang xong"""
        self.refresh_btn.setText("🔄 Refresh")
        if success:
            print("✅ Page loaded successfully")
        else:
            print("❌ Page load failed")
    
    def resizeEvent(self, event):
        """Xử lý resize - web view tự động resize theo layout"""
        super().resizeEvent(event)
        # Web view tự động resize vì đã set stretch factor trong layout

    def qimage_to_ndarray_bgr(qimage: QImage) -> np.ndarray:
        """
        Convert QImage to numpy ndarray (BGR, stride-safe, no scaling).
        Handles row padding (bytesPerLine) correctly to avoid skew.
        """
        qi = qimage.convertToFormat(QImage.Format_RGB888)
        w = qi.width()
        h = qi.height()
        bpl = qi.bytesPerLine()  # stride per row (includes padding)

        ptr = qi.bits()
        # Ensure full buffer is accessible in PySide6
        ptr.setsize(bpl * h)

        # Build 2D buffer (h, bpl), then cut to w*3 and reshape to (h, w, 3)
        arr2d = np.frombuffer(ptr, np.uint8).reshape((h, bpl))
        arr = arr2d[:, :w * 3].reshape((h, w, 3))

        # Convert RGB -> BGR for OpenCV
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def show_region_selector(self):
        """Hiển thị overlay chọn vùng trên chính web_view (theo content rect)"""
        if not self.web_view or self.web_view.width() <= 0:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Cảnh báo", "Vui lòng load web video trước khi chọn vùng")
            return

        try:
            # Lấy vùng content của QWebEngineView (loại trừ border/margin)
            content_rect = self.web_view.contentsRect()  # QRect(x0, y0, w, h)
            self._content_offset = content_rect.topLeft()  # QPoint(x0, y0)

            # Overlay chọn vùng là child của web_view và nằm đúng content rect
            self.region_selector = RegionSelector(parent=self.web_view)
            self.region_selector.setGeometry(content_rect)  # phủ đúng vùng content

            # Lưu offset thực của overlay để quy đổi chính xác sang hệ toạ độ web_view
            try:
                self._overlay_offset = self.region_selector.geometry().topLeft()
            except Exception:
                self._overlay_offset = self._content_offset

            # Kết nối signal
            self.region_selector.region_selected.connect(self.on_region_selected)
            self.region_selector.region_updated.connect(self.on_region_updated)
            self.region_selector.region_completed.connect(self.on_region_completed)

            self.region_selector.show()
            print("🎯 Region selector activated on WebView (content rect)")

        except Exception as e:
            print(f"❌ Failed to show region selector: {e}")
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Lỗi", f"Không thể khởi tạo region selector: {e}")

    def capture_fixed_size(self, width, height):
        """Chọn vùng capture với kích thước cố định - centered trên web view"""
        if not self.web_view or self.web_view.width() <= 0:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Cảnh báo", "Vui lòng load web video trước khi chọn vùng")
            return

        try:
            # Lấy vùng content của QWebEngineView
            content_rect = self.web_view.contentsRect()
            self._content_offset = content_rect.topLeft()

            # Tính toán vị trí để căn giữa
            center_x = content_rect.width() // 2 - width // 2
            center_y = content_rect.height() // 2 - height // 2

            # Đảm bảo vùng không vượt ra ngoài bounds
            center_x = max(0, min(center_x, content_rect.width() - width))
            center_y = max(0, min(center_y, content_rect.height() - height))

            # Tạo region tuple (x, y, width, height) trong hệ tọa độ content
            region = (center_x, center_y, width, height)

            # Chuyển đổi sang hệ tọa độ web_view (ưu tiên overlay offset nếu có)
            offset_pt = getattr(self, "_overlay_offset", getattr(self, "_content_offset", QPoint(0, 0)))
            ax = int(center_x + offset_pt.x())
            ay = int(center_y + offset_pt.y())
            self.selected_region = (ax, ay, int(width), int(height))

            # Cập nhật UI
            self.region_info_label.setText(f"Vùng: {width}x{height} tại ({ax}, {ay})")
            self.clear_region_btn.setEnabled(True)
            print(f"✅ Fixed region selected: {width}x{height} @ ({ax},{ay})")

            # Hiển thị overlay
            self.display_selected_region((ax, ay, int(width), int(height)))

            # Cắt và hiển thị ngay 1 frame
            self.cut_and_display_region((ax, ay, int(width), int(height)))

        except Exception as e:
            print(f"❌ Failed to select fixed size region: {e}")
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Lỗi", f"Không thể chọn vùng: {e}")

    def on_region_updated(self, region):
        """Xử lý khi region được cập nhật real-time"""
        # Có thể thêm xử lý preview ở đây nếu cần
        pass

    def on_region_selected(self, region):
        # region là tọa độ local trong overlay (content rect)
        x, y, width, height = [int(v) for v in region]
        # Chuẩn hóa sang hệ tọa độ của web_view (ưu tiên offset thực từ overlay)
        try:
            overlay_offset = self.region_selector.geometry().topLeft()
        except Exception:
            overlay_offset = getattr(self, "_overlay_offset", getattr(self, "_content_offset", QPoint(0, 0)))
        ax = int(x + overlay_offset.x())
        ay = int(y + overlay_offset.y())
        self.selected_region = (ax, ay, int(width), int(height))

        self.region_info_label.setText(f"Vùng: {width}x{height} tại ({ax}, {ay})")
        self.clear_region_btn.setEnabled(True)
        self.move_region_btn.setEnabled(True)  # ENABLE NÚT DI CHUYỂN
        print(f"✅ Region selected (web_view coords): {width}x{height} @ ({ax},{ay})")

    def on_region_completed(self, region):
        self.on_region_selected(region)
        if hasattr(self, 'region_selector') and self.region_selector:
            self.region_selector.close()
            self.region_selector = None
        self.display_selected_region(region)
        # Cắt tức thì 1 frame để thấy ngay ở Visualization
        self.cut_and_display_region(region)

    def display_selected_region(self, region):
        """Vẽ viền region persistent trong WebView với khả năng di chuyển"""
        if not self.web_view or not region:
            return
        x, y, w, h = [int(v) for v in region]
        if self.region_overlay is None:
            self.region_overlay = RegionOverlay(self.web_view)
        # Luôn đảm bảo parent_widget được set để nhận cập nhật khi di chuyển
        self.region_overlay.parent_widget = self
        self.region_overlay.set_region(x, y, w, h)

    def cut_and_display_region(self, region):
        """Cắt 1 frame để hiển thị ngay ở Visualization (stride-safe)"""
        if not self.web_view or not region:
            return

        # Tạm ẩn overlay trước khi capture
        if hasattr(self, 'region_overlay') and self.region_overlay and self.region_overlay.isVisible():
            self.region_overlay.hide()

        x, y, w, h = region
        pm = self.web_view.grab(QRect(x, y, w, h))

        # Hiện lại overlay sau khi capture
        if hasattr(self, 'region_overlay') and self.region_overlay:
            self.region_overlay.show()

        if pm.isNull():
            return

        qimage = pm.toImage().convertToFormat(QImage.Format_RGB888)

        # SỬA LỖI STRIDE: Xử lý bytesPerLine đúng cách
        width = qimage.width()
        height = qimage.height()
        bytes_per_line = qimage.bytesPerLine()

        ptr = qimage.constBits()
        if not ptr:
            return

        # Sửa lỗi: Copy toàn bộ buffer và xử lý stride
        buf = bytes(ptr)

        # Tạo array với đúng stride, sau đó cắt phần dữ liệu thực tế
        if bytes_per_line == width * 3:
            # Trường hợp đơn giản: không có padding
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3))
        else:
            # Trường hợp phức tạp: có padding, cần xử lý stride
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, bytes_per_line))
            # Chỉ lấy phần dữ liệu thực tế (bỏ padding)
            arr = arr[:, :width * 3].reshape((height, width, 3))

        frame_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        if self.visualization_widget:
            self.visualization_widget.update_region_frame(frame_bgr, (x, y, w, h))
            print(f"✂️ Region cut and displayed: {frame_bgr.shape[1]}x{frame_bgr.shape[0]}")

    def clear_region(self):
        """Xóa vùng chọn"""
        self.selected_region = None
        self.region_info_label.setText("Chưa chọn vùng")
        self.clear_region_btn.setEnabled(False)
        self.move_region_btn.setEnabled(False)
        if self.region_overlay:
            self.region_overlay.hide()
        if self.visualization_widget:
            self.visualization_widget.clear_region_display()
        print("✅ Region cleared")

    def load_video(self):
        """Load video từ URL với better error handling"""
        url = self.url_edit.text().strip()
        if url:
            # Validate URL
            if not (url.startswith('http://') or url.startswith('https://')):
                print(f"⚠️ Invalid URL format: {url}")
                return

            try:
                # Load URL
                from PySide6.QtCore import QUrl
                self.web_view.load(QUrl(url))
                print(f"🔧 Loading video URL: {url}")

                # Connect signals for better feedback
                self._connect_web_signals()

            except Exception as e:
                print(f"❌ Failed to load URL {url}: {e}")

    def _connect_web_signals(self):
        """Connect web view signals for better feedback"""
        try:
            # Disconnect previous signals to avoid duplicates
            try:
                self.web_view.loadStarted.disconnect()
                self.web_view.loadFinished.disconnect()
                self.web_view.loadProgress.disconnect()
            except:
                pass  # Signals might not be connected

            # Connect new signals
            self.web_view.loadStarted.connect(self._on_load_started)
            self.web_view.loadFinished.connect(self._on_load_finished)
            self.web_view.loadProgress.connect(self._on_load_progress)

        except Exception as e:
            print(f"⚠️ Failed to connect web signals: {e}")

    def _ensure_web_view_ready(self):
        """Ensure web view is properly initialized and visible"""
        try:
            if self.web_view:
                # Show the web view
                self.web_view.show()

                # Check if web view has valid dimensions
                width = self.web_view.width()
                height = self.web_view.height()

                if width > 0 and height > 0:
                    print(f"✅ Web view ready: {width}x{height}")
                    return True
                else:
                    print(f"⚠️ Web view dimensions invalid: {width}x{height}")
                    return False
            else:
                print("❌ Web view not available")
                return False
        except Exception as e:
            print(f"❌ Web view ready check failed: {e}")
            return False

    def _on_load_started(self):
        """Handle load started event"""
        print("🌐 WebView: Loading started...")

    def _on_load_progress(self, progress):
        """Handle load progress"""
        if progress % 25 == 0:  # Print every 25%
            print(f"🌐 WebView: Loading progress: {progress}%")

    def _on_load_finished(self, ok):
        """Handle load finished event"""
        if ok:
            print("✅ WebView: Page loaded successfully!")
        else:
            print("❌ WebView: Page load failed!")

    def _capture_current_frame(self):
        """Capture frame từ web_view – KHÔNG scale, crop đúng DPR nếu có region - FIXED STRIDE"""
        try:
            # Rate limit ~10 FPS
            current_time = time.time()
            if hasattr(self, '_last_capture_time') and current_time - self._last_capture_time < 0.1:
                return
            self._last_capture_time = current_time

            # Kiểm tra điều kiện ready
            if not self.web_view or not self.web_capture:
                return
            if (self.web_view.width() <= 50 or self.web_view.height() <= 50 or
                    not self.web_view.isVisible()):
                return

            if hasattr(self, 'region_overlay') and self.region_overlay and self.region_overlay.isVisible():
                self.region_overlay.hide()

            # Luôn grab toàn bộ và crop bằng DPR để chính xác trên HiDPI
            full_pm = self.web_view.grab()
            if full_pm.isNull():
                return

            dpr = full_pm.devicePixelRatio() or 1.0
            qimage = full_pm.toImage().convertToFormat(QImage.Format_RGB888)

            # Nếu có region -> crop theo DPR
            if self.selected_region:
                x, y, w, h = self.selected_region  # toạ độ LOCAL theo web_view (CSS px)
                rx, ry = int(x * dpr), int(y * dpr)
                rw, rh = int(w * dpr), int(h * dpr)

                # Clamp vào bounds của QImage
                rx = max(0, min(rx, qimage.width() - 1))
                ry = max(0, min(ry, qimage.height() - 1))
                rw = max(1, min(rw, qimage.width() - rx))
                rh = max(1, min(rh, qimage.height() - ry))
                qimage = qimage.copy(rx, ry, rw, rh)
            else:
                # Nếu không có region, sử dụng toàn bộ ảnh
                rx, ry, rw, rh = 0, 0, qimage.width(), qimage.height()

            w, h = qimage.width(), qimage.height()
            if w <= 10 or h <= 10:
                return

            # FIX STRIDE ISSUE: Xử lý bytesPerLine đúng cách
            bytes_per_line = qimage.bytesPerLine()
            ptr = qimage.constBits()
            if not ptr:
                return

            buf = bytes(ptr)

            # Xử lý stride alignment
            if bytes_per_line == w * 3:
                # Không có padding - trường hợp đơn giản
                arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
            else:
                # Có padding - cần xử lý stride
                arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, bytes_per_line))
                # Chỉ lấy phần dữ liệu thực tế (bỏ padding ở cuối mỗi dòng)
                arr = arr[:, :w * 3].reshape((h, w, 3))

            frame_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

            # Đẩy frame xuống WebCapture (worker -> Visualization)
            self.web_capture.update_frame_from_main_thread(frame_bgr)

        except Exception as e:
            if "not visible" not in str(e).lower() and "grab" not in str(e).lower():
                print(f"⚠️ Frame capture error in WebVideoWidget: {e}")

    def get_web_view(self):
        """Get web view for capture"""
        return self.web_view


class ModernButton(QPushButton):
    """Nút bấm hiện đại với animation (copy từ video_processing_app_new.py)"""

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
                background-color: #e0e0e0;
                color: #b0b0b0;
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
        return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))

    def rgb_to_hex(self, rgb):
        """Chuyển RGB sang hex"""
        return '#{:02x}{:02x}{:02x}'.format(*rgb)


from ultralytics import YOLO


class EnhancedOpenCVDataCollector(QMainWindow):
    """Ứng dụng chính thu thập dữ liệu OpenCV - MỞ RỘNG HỖ TRỢ WEB VIDEO"""

    def __init__(self):
        super().__init__()
        self.collection_worker = None
        self.config = self.load_default_config()
        
        # Load YOLO model với error handling tốt hơn và đường dẫn tương thích với exe
        self.model = None
        try:
            model_path = get_model_path('best.pt')
            if YOLO_AVAILABLE:
                if os.path.exists(model_path):
                    self.model = YOLO(model_path)
                    print(f"✅ YOLO model loaded successfully: {model_path}")
                else:
                    print(f"⚠️ Model file not found: {model_path}")
                    print("⚠️ Continuing without model - some features will be disabled")
            else:
                print("⚠️ YOLO not available - some features will be disabled")
        except Exception as e:
            print(f"❌ Error loading YOLO model: {e}")
            import traceback
            traceback.print_exc()
            print("⚠️ Continuing without model - some features will be disabled")
            self.model = None
        # self.model = YOLO('yolov8n.pt')

        # Async video processor for smart splitting
        # enable_recognition_visualization sẽ được cập nhật khi cần
        # Sử dụng get_model_path để đảm bảo đường dẫn đúng
        model_path_for_async = get_model_path('best.pt')
        self.async_video_processor = AsyncVideoProcessor(model_path_for_async, 0.8, enable_recognition_visualization=False)
        self.async_video_processor.set_callbacks(
            progress_callback=self.on_video_processing_progress,
            result_callback=self.on_video_processing_complete,
            error_callback=self.on_video_processing_error
        )

        # Setup UI components
        self.setup_ui()
        self.setup_styling()
        self.setup_web_frame_bridge()

        # Set window icon bằng Functions (hỗ trợ EXE qua sys._MEIPASS)
        try:
            icon_path = Functions.set_svg_icon("logo.ico") or Functions.set_svg_icon("logo.png")
            if icon_path:
                self.setWindowIcon(QIcon(icon_path))
            else:
                self.setWindowIcon(QIcon())
        except Exception:
            self.setWindowIcon(QIcon())

    def get_icon(self, icon_name: str = "logo.png") -> QIcon:
        """Trả về QIcon từ tên file bằng Functions, ưu tiên .ico nếu có.

        - Tự động hoạt động cả khi chạy từ source và khi đóng gói EXE.
        - Thử "resources/icons" cho cả PNG/ICO.
        """
        try:
            # Ưu tiên ICO khi có yêu cầu logo
            if icon_name.lower() == "logo.png":
                ico_path = Functions.set_svg_icon("logo.ico")
                if ico_path:
                    return QIcon(ico_path)

            path = Functions.set_svg_icon(icon_name)
            if path:
                return QIcon(path)

            # Fallback cuối cùng
            return QIcon()
        except Exception:
            return QIcon()

    def load_default_config(self):
        """Tải cấu hình mặc định - OPTIMIZED FOR SMOOTHNESS - REMOVED FORCED SIZES"""
        return {
            'collection_mode': 'screen',
            'camera_id': 0,
            'video_path': '',
            'web_url': 'https://www.youtube.com/watch?v=jE5f8yBFLdc',

            # Region capture settings - MỚI
            'capture_region_enabled': False,
            'capture_x': 0,
            'capture_y': 0,
            'capture_width': 800,
            'capture_height': 600,

            # 'target_fps': 15,
            'target_image_size': 533,  # Sử dụng giá trị từ aspect ratio
            'buffer_size': 50,
            'default_category': 'default',
            'preprocessing_enabled': True,
            'use_hsv_thresholding': False,
            'use_canny_edge': False,
            'use_yolo_detection': False,

            'auto_save_enabled': False,
            'auto_save_directory': '',
            'auto_save_clean_folder': True,

            'frame_save_interval': 1.0,  # Mặc định 1 giây lưu 1 frame
            'frame_save_enabled': True,  # Bật/tắt tính năng lưu frame theo interval

            # OPTIMAL TRAINING SETTINGS
            'target_fps': 30,  # Giảm FPS thu thập
            'use_original_fps': True,  # Giữ FPS gốc cho video output
            'keep_original_speed': True,  # Quan trọng cho playback

            # Video export vẫn giữ FPS gốc
            'original_video_fps': 23.81,  # FPS gốc của video YouTube

            # NEW: Data collection method settings - REMOVED FORCED SIZES
            'data_collection_method': 'opencv',  # 'opencv' or 'yolo8'
            'maintain_aspect_ratio': True,  # Always maintain

            # Aspect ratio and sizing controls - NEW (sử dụng chính)
            'aspect_ratio': '16:9',
            'target_width': 800,
            'target_height': 450,  # Calculated for 16:9 aspect ratio

            'web_capture_width': 800,
            'web_capture_height': 450,

            'hsv_lower_h': 0,
            'hsv_lower_s': 50,
            'hsv_lower_v': 50,
            'hsv_upper_h': 180,
            'hsv_upper_s': 255,
            'hsv_upper_v': 255,

            # Export Format Settings
            'export_type': 'image',  # 'image' or 'video'
            'image_format': 'JPG',  # 'JPG' or 'PNG'
            'video_format': 'MP4',
            'video_codec': 'H.264',  # 'H.264' or 'MJPEG'
            'video_fps': 30,
            'video_crf': 22,  # For H.264 (18-23 good quality, 28+ smaller size)
            'video_preset': 'medium',
            # For H.264 (ultrafast, superfast, veryfast, faster, fast, medium, slow, slower, veryslow)
            'video_resolution': '640x640',
            # '640x640', '416x416', '720p (1280x720)', '480p (854x480)', '360p (640x360)', 'Custom'
            'video_custom_width': 640,
            'video_custom_height': 640,

            # NEW: Color space conversion options
            'color_conversion': 'BGR2GRAY',  # Mặc định: BGR to Gray
            'available_color_conversions': {
                'BGR to Gray': cv2.COLOR_BGR2GRAY,
                'BGR to RGB': cv2.COLOR_BGR2RGB,
                'BGR to HSV': cv2.COLOR_BGR2HSV,
                'None (Keep BGR)': None
            },

            # NEW: Canny edge detection settings
            'canny_low_threshold': 119,
            'canny_high_threshold': 250,
            'use_custom_canny': False,  # Tùy chọn sử dụng Canny tùy chỉnh
        }

    def setup_ui(self):
        """Thiết lập giao diện người dùng - Layout thống nhất không dùng tab"""
        self.setWindowTitle("Capture Screen")
        self.setGeometry(100, 100, 1600, 1000)

        # Widget chính
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Layout chính - Vertical
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # === PHẦN TRÊN: Web Video + Visualization (7:3) ===
        top_splitter = PySplitter(Qt.Horizontal)

        # Left panel: Web Video (70%)
        web_panel = QFrame()
        web_panel.setObjectName("webPanel")
        web_panel.setAttribute(Qt.WA_StyledBackground, True)
        web_panel.setStyleSheet("""
            #webPanel {
                background-color: #1e1e1e;
                border: 1px solid #444444;
                border-radius: 8px;
            }
        """)
        web_layout = QVBoxLayout(web_panel)
        web_layout.setContentsMargins(5, 5, 5, 5)
        self.web_video_widget = WebVideoWidget()
        web_layout.addWidget(self.web_video_widget, 1)

        # Right panel: Visualization (30%)
        viz_panel = QFrame()
        viz_panel.setObjectName("vizPanel")
        viz_panel.setAttribute(Qt.WA_StyledBackground, True)
        viz_panel.setStyleSheet("""
            #vizPanel {
                background-color: #1e1e1e;
                border: 1px solid #444444;
                border-radius: 8px;
            }
        """)
        viz_layout = QVBoxLayout(viz_panel)
        viz_layout.setContentsMargins(5, 5, 5, 5)
        self.visualization_widget = DataVisualizationWidget()
        viz_layout.addWidget(self.visualization_widget, 1)

        # === VIDEO TIMELINE SLIDER (CHỈ HIỂN THỊ TRONG CHẾ ĐỘ VIDEO FILE) ===
        # Video timeline control panel
        self.timeline_panel = QFrame()
        self.timeline_panel.setObjectName("timelinePanel")
        self.timeline_panel.setAttribute(Qt.WA_StyledBackground, True)
        self.timeline_panel.setStyleSheet("""
            #timelinePanel {
                background-color: #2a2a2a;
                border: 1px solid #555555;
                border-radius: 4px;
                padding: 5px;
                margin: 2px;
            }
        """)
        timeline_layout = QVBoxLayout(self.timeline_panel)
        timeline_layout.setContentsMargins(5, 5, 5, 5)
        timeline_layout.setSpacing(3)

        # Video timeline slider
        self.video_timeline_slider = PySlider()
        self.video_timeline_slider.setOrientation(Qt.Horizontal)
        self.video_timeline_slider.setMinimum(0)
        self.video_timeline_slider.setMaximum(1000)
        self.video_timeline_slider.setValue(0)
        self.video_timeline_slider.setVisible(False)  # Ẩn mặc định
        self.video_timeline_slider.setToolTip("")

        # Timeline info label (frame và time)
        self.timeline_info_label = QLabel("Frame: 0/0 | Time: 00:00")
        self.timeline_info_label.setAlignment(Qt.AlignCenter)
        self.timeline_info_label.setStyleSheet("""
            QLabel {
                color: #cccccc;
                font-size: 10px;
                background-color: transparent;
                border: none;
                padding: 2px;
            }
        """)
        self.timeline_info_label.setVisible(False)  # Ẩn mặc định

        # Thêm vào layout
        timeline_layout.addWidget(self.timeline_info_label)
        timeline_layout.addWidget(self.video_timeline_slider)

        # Thêm timeline panel vào visualization layout
        viz_layout.addWidget(self.timeline_panel, 0)

        # Thêm vào splitter với tỷ lệ 7:3
        top_splitter.addWidget(web_panel)
        top_splitter.addWidget(viz_panel)
        top_splitter.setStretchFactor(0, 7)
        top_splitter.setStretchFactor(1, 3)
        top_splitter.setSizes([700, 300])

        main_layout.addWidget(top_splitter, 2)  # Chiếm 2/3 không gian

        # === PHẦN DƯỚI: Settings Panel (Rút gọn) với collapse button ===
        self.setup_unified_settings_panel()
        # Settings panel sẽ được thêm với stretch factor để có thể collapse
        main_layout.addWidget(self.settings_panel, 1)  # Chiếm 1/3 không gian (có thể thay đổi khi collapse)

        # Lưu lại main_layout và top_splitter để điều chỉnh stretch factor động
        self.main_layout = main_layout
        self.top_splitter = top_splitter
        self.settings_panel_stretch = 1  # Stretch factor ban đầu của settings panel
        self.top_splitter_stretch = 2  # Stretch factor ban đầu của top_splitter

        # Khởi tạo chiều cao settings panel sau khi UI được render
        from PySide6.QtCore import QTimer
        QTimer.singleShot(500, self._initialize_settings_panel_height)

        # Bridge Web → Viz for instant region preview
        if hasattr(self, 'web_video_widget') and hasattr(self, 'visualization_widget'):
            if self.web_video_widget and self.visualization_widget:
                self.web_video_widget.visualization_widget = self.visualization_widget

        # Status bar
        self.status_label = QLabel("Ready")
        main_layout.addWidget(self.status_label)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        # === VIDEO TIMELINE SIGNAL CONNECTIONS ===
        # Video timeline state variables
        self._is_dragging_timeline = False
        self._video_total_frames = 0
        self._video_fps = 0.0
        self._current_frame = 0

        # Connect timeline slider signals
        self.video_timeline_slider.sliderPressed.connect(self._on_timeline_press)
        self.video_timeline_slider.sliderReleased.connect(self._on_timeline_release)
        self.video_timeline_slider.valueChanged.connect(self._on_timeline_value_changed)

    def _on_timeline_updated(self, total_frames, fps):
        """Cập nhật timeline khi video được mở"""
        try:
            print(f"🎬 [TIMELINE] Signal received: {total_frames} frames, {fps:.2f} FPS")

            # Cập nhật biến nội bộ
            self._video_total_frames = total_frames
            self._video_fps = fps if fps > 0 else 30.0  # Default to 30 FPS if invalid
            self._current_frame = 0

            # Đảm bảo total_frames hợp lệ
            if total_frames <= 0:
                print(f"⚠️ Invalid total_frames: {total_frames}, skipping timeline update")
                return

            # Cập nhật slider (tạm thời block signals để tránh trigger events)
            self.video_timeline_slider.blockSignals(True)
            # Slider range: 0 to total_frames-1 (vì frame numbers bắt đầu từ 0)
            self.video_timeline_slider.setMaximum(max(0, total_frames - 1))
            self.video_timeline_slider.setMinimum(0)
            self.video_timeline_slider.setValue(0)
            self.video_timeline_slider.blockSignals(False)

            # Hiển thị timeline
            self.video_timeline_slider.setVisible(True)
            self.timeline_info_label.setVisible(True)
            self.timeline_panel.setVisible(True)

            # Cập nhật thông tin
            self._update_timeline_info(0)

            # Timeline sẽ được cập nhật tự động qua signal frame_position_changed
            # Worker sẽ emit signal mỗi khi đọc frame trong run loop
            print(f"✅ [TIMELINE] Initialized: {total_frames} frames, {fps:.2f} FPS")
            print(f"✅ [TIMELINE] Slider range: 0 to {total_frames - 1}")
            print(
                f"✅ [TIMELINE] Variables: _video_total_frames={self._video_total_frames}, _video_fps={self._video_fps}")

        except Exception as e:
            print(f"❌ Timeline update error: {e}")
            import traceback
            traceback.print_exc()

    def _on_timeline_press(self):
        """Xử lý khi bắt đầu kéo timeline"""
        try:
            self._is_dragging_timeline = True
            # Dừng cập nhật timeline tự động khi đang kéo
            self.stop_timeline_updates()
            print("🎬 Timeline drag started - updates paused")
        except Exception as e:
            print(f"❌ Timeline press error: {e}")

    def _on_timeline_release(self):
        """Xử lý khi thả timeline - thực hiện seek"""
        try:
            if self._is_dragging_timeline and self.collection_worker:
                target_frame = self.video_timeline_slider.value()

                # Đảm bảo frame trong phạm vi hợp lệ
                if self._video_total_frames > 0:
                    target_frame = max(0, min(target_frame, self._video_total_frames - 1))

                print(f"🎬 Seeking to frame: {target_frame}/{self._video_total_frames}")

                # Gửi yêu cầu seek đến worker (thread-safe)
                if hasattr(self.collection_worker, 'video_seek_requested'):
                    self.collection_worker.video_seek_requested.emit(target_frame)
                else:
                    # Fallback: gọi trực tiếp seek method trong worker thread
                    if hasattr(self.collection_worker, '_seek_video_frame'):
                        # Use QMetaObject.invokeMethod for thread-safe call
                        from PySide6.QtCore import QMetaObject, Qt
                        QMetaObject.invokeMethod(
                            self.collection_worker,
                            '_seek_video_frame',
                            Qt.QueuedConnection,
                            target_frame
                        )

                # Cập nhật thông tin ngay lập tức (UI feedback)
                self._current_frame = target_frame
                self._update_timeline_info(target_frame)

            # Resume timeline updates sau khi seek hoàn tất
            self._is_dragging_timeline = False
            # Đợi một chút trước khi resume để seek hoàn tất
            from PySide6.QtCore import QTimer
            QTimer.singleShot(200, self._resume_timeline_updates)

        except Exception as e:
            print(f"❌ Timeline seek error: {e}")
            import traceback
            traceback.print_exc()
            self._is_dragging_timeline = False
            self._resume_timeline_updates()

    def _resume_timeline_updates(self):
        """Tiếp tục cập nhật timeline sau khi seek hoàn tất"""
        try:
            if (hasattr(self, 'collection_worker') and
                    self.collection_worker and
                    self.collection_worker.collection_mode == 'video' and
                    not self._is_dragging_timeline):
                self.start_timeline_updates()
                print("🎬 Timeline updates resumed")
        except Exception as e:
            print(f"❌ Resume timeline updates error: {e}")

    def _on_timeline_value_changed(self, value):
        """Xử lý khi giá trị timeline thay đổi"""
        try:
            # Chỉ cập nhật thông tin UI khi đang kéo (không seek)
            # Khi không kéo, timeline được cập nhật bởi _update_timeline_during_playback
            if self._is_dragging_timeline:
                # Cập nhật thông tin hiển thị khi đang kéo
                self._update_timeline_info(value)
        except Exception as e:
            print(f"❌ Timeline value change error: {e}")

    def _update_timeline_info(self, frame_number):
        """Cập nhật thông tin timeline - ENHANCED VERSION"""
        try:
            # Đảm bảo có thông tin video hợp lệ
            if self._video_total_frames <= 0 or self._video_fps <= 0:
                # Hiển thị thông báo lỗi nếu chưa có thông tin video
                self.timeline_info_label.setText("Frame: 0/0 | Time: 00:00/00:00")
                return

            # Tính toán thời gian
            current_time = frame_number / self._video_fps
            total_time = self._video_total_frames / self._video_fps

            # Định dạng thời gian: phút:giây
            current_minutes = int(current_time // 60)
            current_seconds = int(current_time % 60)
            total_minutes = int(total_time // 60)
            total_seconds = int(total_time % 60)

            current_time_str = f"{current_minutes:02d}:{current_seconds:02d}"
            total_time_str = f"{total_minutes:02d}:{total_seconds:02d}"

            # Thêm phần trăm tiến độ
            progress_percent = (frame_number / self._video_total_frames) * 100 if self._video_total_frames > 0 else 0

            # Cập nhật frame number (1-based cho display)
            display_frame = frame_number + 1
            info_text = f"Frame: {display_frame}/{self._video_total_frames} | Time: {current_time_str}/{total_time_str} | {progress_percent:.1f}%"

            # Cập nhật label
            self.timeline_info_label.setText(info_text)

            # Force update UI để đảm bảo thay đổi được hiển thị ngay
            self.timeline_info_label.update()
            self.video_timeline_slider.update()

        except Exception as e:
            print(f"❌ [UI] Timeline info update error: {e}")
            import traceback
            traceback.print_exc()

    def setup_timeline_updates(self):
        """Thiết lập cập nhật timeline trong thời gian thực"""
        # NOTE: Timeline updates bây giờ được thực hiện qua signal frame_position_changed
        # từ worker thread, không cần timer nữa. Giữ lại function này để tương thích ngược.
        # Timer không còn cần thiết vì worker emit signal mỗi khi đọc frame
        if not hasattr(self, 'timeline_update_timer'):
            # Tạo timer rỗng để tránh lỗi nếu code khác gọi start_timeline_updates()
            self.timeline_update_timer = QTimer()

        # NOTE: timeline_updated và frame_position_changed signals đã được connect trong start_collection()
        # Không cần connect lại ở đây để tránh duplicate connections

    def _on_frame_position_changed(self, current_frame):
        """Xử lý khi frame position thay đổi (từ worker thread)"""
        try:
            # Debug: log để kiểm tra signal có được nhận không
            if not hasattr(self, '_frame_position_debug_count'):
                self._frame_position_debug_count = 0
            self._frame_position_debug_count += 1

            # In log thường xuyên hơn để debug (mỗi 10 frame)
            if self._frame_position_debug_count % 10 == 0:
                print(
                    f"🎬 [UI] Frame position signal received: {current_frame} (total: {self._video_total_frames}, count: {self._frame_position_debug_count})")

            # QUAN TRỌNG: Không cập nhật timeline nếu người dùng đang kéo
            if self._is_dragging_timeline:
                if self._frame_position_debug_count % 10 == 0:
                    print("⏸️ [UI] Timeline update skipped: user is dragging")
                return

            # Kiểm tra xem có thông tin video hợp lệ không
            if self._video_total_frames <= 0:
                if self._frame_position_debug_count <= 5 or self._frame_position_debug_count % 30 == 0:
                    print(f"⚠️ [UI] Invalid video info: total_frames={self._video_total_frames}, fps={self._video_fps}")
                return

            # Đảm bảo frame trong phạm vi hợp lệ
            if current_frame < 0:
                current_frame = 0
            if current_frame >= self._video_total_frames:
                current_frame = self._video_total_frames - 1

            # Cập nhật slider và thông tin (luôn cập nhật để đảm bảo UI được refresh)
            # Block signals để tránh trigger valueChanged khi đang tự động cập nhật
            try:
                self.video_timeline_slider.blockSignals(True)
                self.video_timeline_slider.setValue(current_frame)
                self.video_timeline_slider.blockSignals(False)

                self._current_frame = current_frame
                self._update_timeline_info(current_frame)

                # Debug: log khi cập nhật thành công
                if self._frame_position_debug_count % 30 == 0:
                    print(f"✅ [UI] Timeline updated: slider={current_frame}, info updated")
            except Exception as slider_error:
                print(f"❌ [UI] Error updating slider: {slider_error}")
                import traceback
                traceback.print_exc()

        except Exception as e:
            print(f"❌ [UI] Frame position update error: {e}")
            import traceback
            traceback.print_exc()

    def _update_timeline_during_playback(self):
        """Cập nhật timeline trong quá trình phát video - DEPRECATED
        Sử dụng _on_frame_position_changed thay thế (signal từ worker)
        """
        # Không cần làm gì ở đây nữa vì frame position được cập nhật qua signal
        # Giữ lại function này để tránh lỗi nếu timer vẫn gọi
        pass

    def start_timeline_updates(self):
        """Bắt đầu cập nhật timeline"""
        if hasattr(self, 'timeline_update_timer'):
            self.timeline_update_timer.start()

    def stop_timeline_updates(self):
        """Dừng cập nhật timeline"""
        if hasattr(self, 'timeline_update_timer'):
            self.timeline_update_timer.stop()

    def on_video_processing_progress(self, progress, message=""):
        """Callback cho tiến độ xử lý video"""
        self.progress_bar.setValue(progress)
        if message:
            self.status_label.setText(f"Processing: {message}")
            logger.info(f"Video processing progress: {progress}% - {message}")
        else:
            self.status_label.setText(f"Processing video... {progress}%")
            logger.info(f"Video processing progress: {progress}%")

        # Cập nhật UI
        QApplication.processEvents()

    def on_video_processing_complete(self, result):
        """Callback khi xử lý video hoàn thành"""
        self.progress_bar.setVisible(False)

        total_matches = result.get('total_matches', 0)
        output_dir = result.get('output_directory', '')
        video_path = result.get('video_path', '')

        self.status_label.setText(f"✅ Video processing complete! Saved {total_matches} matches")

        # Log completion details
        logger.info(f"Video processing completed successfully:")
        logger.info(f"  - Video: {video_path}")
        logger.info(f"  - Total matches saved: {total_matches}")
        logger.info(f"  - Output directory: {output_dir}")

        # Hiển thị thông báo chi tiết
        QMessageBox.information(
            self,
            "Video Processing Complete",
            f"Successfully processed video: {os.path.basename(video_path)}\n"
            f"Total matches saved: {total_matches}\n"
            f"Output directory: {output_dir}"
        )

        print(f"🎉 Video processing complete: {total_matches} matches saved to {output_dir}")

    def on_video_processing_error(self, error_message):
        """Callback khi xử lý video gặp lỗi"""
        self.progress_bar.setVisible(False)
        self.status_label.setText("❌ Video processing failed")

        # Log error details
        logger.error(f"Video processing failed: {error_message}")

        # Hiển thị thông báo lỗi
        QMessageBox.critical(
            self,
            "Video Processing Error",
            f"Failed to process video:\n{error_message}"
        )

        print(f"❌ Video processing error: {error_message}")

    def start_smart_video_splitting(self, video_path=None):
        """Bắt đầu tách video thông minh với YOLOv8"""
        logger.info("Starting smart video splitting process")

        if not video_path:
            # Mở dialog chọn video
            video_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select Video for Smart Splitting",
                "",
                "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*.*)"
            )

        if not video_path:
            logger.info("No video file selected - operation cancelled")
            return

        if not os.path.exists(video_path):
            logger.warning(f"Video file does not exist: {video_path}")
            QMessageBox.warning(self, "Invalid File", "Selected video file does not exist.")
            return

        logger.info(f"Video file selected: {video_path}")

        # Lấy thư mục đầu ra từ "Save Dir:" nếu có, nếu không thì hiển thị dialog
        output_dir = ''

        # Ưu tiên lấy từ UI label "Save Dir:" nếu có
        if hasattr(self, 'auto_save_dir_label'):
            label_text = self.auto_save_dir_label.text().strip()
            if label_text and label_text not in ['Not selected', 'Chưa chọn thư mục', '']:
                output_dir = label_text
                logger.info(f"Using directory from Save Dir: {output_dir}")

        # Fallback về config nếu label chưa có
        if not output_dir:
            output_dir = self.config.get('auto_save_directory', '')

        # Nếu vẫn chưa có, hiển thị dialog chọn thư mục
        if not output_dir or not os.path.exists(output_dir):
            output_dir = QFileDialog.getExistingDirectory(
                self,
                "Select Output Directory",
                os.path.dirname(video_path) if video_path else ""
            )

            if not output_dir:
                logger.info("No output directory selected - operation cancelled")
                return

            logger.info(f"Output directory selected from dialog: {output_dir}")
        else:
            logger.info(f"Output directory from Save Dir: {output_dir}")

        # Kiểm tra nếu đang xử lý
        if self.async_video_processor.processing:
            logger.warning("Attempted to start video processing while another process is running")
            QMessageBox.warning(self, "Processing", "Video processing is already in progress.")
            return

        # Bắt đầu xử lý bất đồng bộ
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Starting smart video splitting...")

        logger.info(f"🚀 Starting smart video splitting for: {video_path}")

        # Cập nhật enable_recognition_visualization từ config hoặc checkbox nếu có
        if hasattr(self, 'recognition_visualization_checkbox'):
            enable_viz = self.recognition_visualization_checkbox.isChecked()
            self.async_video_processor.enable_recognition_visualization = enable_viz
        elif hasattr(self, 'config'):
            enable_viz = self.config.get('enable_recognition_visualization', False)
            self.async_video_processor.enable_recognition_visualization = enable_viz

        self.async_video_processor.process_video_async(video_path, output_dir)

    def stop_video_processing(self):
        """Dừng xử lý video (implementation for future use)"""
        # Note: Current implementation processes video in separate thread but doesn't support cancellation
        # This is a placeholder for future enhancement
        QMessageBox.information(self, "Info",
                                "Video processing cannot be stopped once started. Please wait for completion.")

    def setup_unified_settings_panel(self):
        """Thiết lập panel settings rút gọn và gọn gàng - nằm dưới visualization"""
        # Tạo scroll area để có thể cuộn nếu settings quá nhiều
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setStyleSheet("""
            QScrollArea {
                background-color: #1e1e1e;
                border: none;
            }
        """)

        # Container widget cho settings
        settings_container = QWidget()
        settings_layout = QHBoxLayout(settings_container)
        settings_layout.setContentsMargins(10, 10, 10, 10)
        settings_layout.setSpacing(10)

        # === CỘT TRÁI: Collection Mode & Basic Settings ===
        left_col = QFrame()
        left_col.setObjectName("settingsLeftCol")
        left_col.setAttribute(Qt.WA_StyledBackground, True)
        left_col.setStyleSheet("""
            #settingsLeftCol {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 8px;
            }
        """)
        left_layout = QVBoxLayout(left_col)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(8)

        # Collection mode selection - Sử dụng PyRadioToggle
        mode_panel = QGroupBox("Collection Mode")
        mode_layout = QHBoxLayout(mode_panel)

        # Screen mode
        screen_container = QHBoxLayout()
        screen_container.addWidget(QLabel("Screen:"))
        self.screen_radio = PyRadioToggle(
            width=40,
            bg_color="#333333",
            circle_color="#DDD",
            active_color="#00bcd4",
            border_color="#555555",
            border_thickness=1,
            border_radius=10
        )
        self.screen_radio.setChecked(True)
        screen_container.addWidget(self.screen_radio)
        screen_container.addStretch()
        mode_layout.addLayout(screen_container)

        # Camera mode
        camera_container = QHBoxLayout()
        camera_container.addWidget(QLabel("Camera:"))
        self.camera_radio = PyRadioToggle(
            width=40,
            bg_color="#333333",
            circle_color="#DDD",
            active_color="#00bcd4",
            border_color="#555555",
            border_thickness=1,
            border_radius=10
        )
        camera_container.addWidget(self.camera_radio)
        camera_container.addStretch()
        mode_layout.addLayout(camera_container)

        # Video mode
        video_container = QHBoxLayout()
        video_container.addWidget(QLabel("Video:"))
        self.video_radio = PyRadioToggle(
            width=40,
            bg_color="#333333",
            circle_color="#DDD",
            active_color="#00bcd4",
            border_color="#555555",
            border_thickness=1,
            border_radius=10
        )
        video_container.addWidget(self.video_radio)
        video_container.addStretch()
        mode_layout.addLayout(video_container)

        # Web mode
        web_container = QHBoxLayout()
        web_container.addWidget(QLabel("Website:"))
        self.web_radio = PyRadioToggle(
            width=40,
            bg_color="#333333",
            circle_color="#DDD",
            active_color="#00bcd4",
            border_color="#555555",
            border_thickness=1,
            border_radius=10
        )
        web_container.addWidget(self.web_radio)
        web_container.addStretch()
        mode_layout.addLayout(web_container)

        # Tạo button group để đảm bảo chỉ một radio được chọn
        self.mode_group = QButtonGroup()
        self.mode_group.addButton(self.screen_radio, 1)
        self.mode_group.addButton(self.camera_radio, 2)
        self.mode_group.addButton(self.video_radio, 3)
        self.mode_group.addButton(self.web_radio, 4)
        self.screen_radio.toggled.connect(self._on_mode_changed)
        self.camera_radio.toggled.connect(self._on_mode_changed)
        self.video_radio.toggled.connect(self._on_mode_changed)
        self.web_radio.toggled.connect(self._on_mode_changed)

        left_layout.addWidget(mode_panel)

        # Web/Video file selection (compact)
        self.web_panel = QGroupBox("Website Selection")
        web_panel_layout = QHBoxLayout(self.web_panel)
        self.web_url_label = QLabel("Default video")
        self.web_url_label.setWordWrap(True)
        self.web_url_label.setStyleSheet("""
            QLabel {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 5px;
                color: #e0e0e0;
            }
        """)
        web_panel_layout.addWidget(self.web_url_label, 1)
        self.load_web_btn = QPushButton("Load...")
        self.load_web_btn.clicked.connect(self._load_web_video)
        web_panel_layout.addWidget(self.load_web_btn)
        self.web_panel.setVisible(False)
        left_layout.addWidget(self.web_panel)

        self.video_panel = QGroupBox("Video File")
        video_panel_layout = QHBoxLayout(self.video_panel)
        self.video_file_label = QLabel("No video selected")
        self.video_file_label.setWordWrap(True)
        self.video_file_label.setStyleSheet("""
            QLabel {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 5px;
                color: #e0e0e0;
            }
        """)
        video_panel_layout.addWidget(self.video_file_label, 1)
        self.browse_video_btn = QPushButton("Browse...")
        self.browse_video_btn.clicked.connect(self._browse_video_file)
        video_panel_layout.addWidget(self.browse_video_btn)
        self.video_panel.setVisible(False)
        left_layout.addWidget(self.video_panel)

        # Basic capture settings - sắp xếp cùng loại trên cùng 1 dòng
        # Tạo container để chứa Capture Settings và các nút Start/Stop/Save
        capture_container = QWidget()
        capture_container_layout = QHBoxLayout(capture_container)
        capture_container_layout.setContentsMargins(0, 0, 0, 0)

        capture_panel = QGroupBox("Capture Settings")
        capture_layout = QVBoxLayout(capture_panel)

        # Dòng 1: FPS, Buffer, Save Interval (cùng loại SpinBox)
        spinbox_row = QHBoxLayout()
        self.fps_spinbox_widget = PySpinBox("FPS:", "#e0e0e0", "15", width=120, spinbox_width=70, spinbox_height=30)
        self.fps_spinbox_widget.set_range(1, 30)
        self.fps_spinbox_widget.set_value(15)
        spinbox_row.addWidget(self.fps_spinbox_widget)
        self.fps_spinbox = self.fps_spinbox_widget.spin_box  # Lưu reference để tương thích

        self.buffer_spinbox_widget = PySpinBox("Buffer:", "#e0e0e0", "100", width=120, spinbox_width=70,
                                               spinbox_height=30)
        self.buffer_spinbox_widget.set_range(10, 1000)
        self.buffer_spinbox_widget.set_value(100)
        spinbox_row.addWidget(self.buffer_spinbox_widget)
        self.buffer_spinbox = self.buffer_spinbox_widget.spin_box  # Lưu reference để tương thích

        # Save Interval vẫn dùng QDoubleSpinBox vì PySpinBox không hỗ trợ double
        save_interval_layout = QHBoxLayout()
        save_interval_layout.addWidget(QLabel("Save Interval (s):"))
        self.save_interval_spinbox = QDoubleSpinBox()
        self.save_interval_spinbox.setRange(0.1, 10.0)  # Phạm vi 0.1s đến 10s
        self.save_interval_spinbox.setValue(3.0)  # Mặc định 3 giây

        self.save_interval_spinbox.setSingleStep(0.5)  # Bước nhảy 0.5 giây
        self.save_interval_spinbox.setDecimals(1)
        self.save_interval_spinbox.setFixedWidth(70)
        save_interval_layout.addWidget(self.save_interval_spinbox)
        save_interval_widget = QWidget()
        save_interval_widget.setLayout(save_interval_layout)
        spinbox_row.addWidget(save_interval_widget)
        spinbox_row.addStretch()
        capture_layout.addLayout(spinbox_row)

        # Dòng 2: Các checkbox cùng loại
        checkbox_row = QHBoxLayout()
        self.enable_save_interval_checkbox = PyCheckBox("Enable interval save")
        self.enable_save_interval_checkbox.setChecked(True)
        checkbox_row.addWidget(self.enable_save_interval_checkbox)

        self.full_frame_recorder_checkbox = QCheckBox("Full Frame Recorder")
        self.full_frame_recorder_checkbox.setChecked(False)
        self.full_frame_recorder_checkbox.setToolTip(
            "Lấy toàn bộ frame từ video nguồn, giữ FPS gốc và không giảm thông số")
        self.full_frame_recorder_checkbox.toggled.connect(self._on_full_frame_recorder_toggled)
        checkbox_row.addWidget(self.full_frame_recorder_checkbox)

        self.auto_save_checkbox = PyCheckBox("Auto-save to folder")
        self.auto_save_checkbox.setChecked(False)
        self.auto_save_checkbox.toggled.connect(self._on_auto_save_toggled)
        checkbox_row.addWidget(self.auto_save_checkbox)

        self.auto_save_clean_checkbox = PyCheckBox("Clean Data")
        self.auto_save_clean_checkbox.setChecked(True)
        checkbox_row.addWidget(self.auto_save_clean_checkbox)
        checkbox_row.addStretch()
        capture_layout.addLayout(checkbox_row)

        # Auto-save directory (compact)
        auto_save_dir_layout = QHBoxLayout()
        auto_save_dir_layout.addWidget(QLabel("Save Dir:"))
        self.auto_save_dir_label = QLabel("Not selected")
        self.auto_save_dir_label.setWordWrap(True)
        self.auto_save_dir_label.setMinimumHeight(25)
        self.auto_save_dir_label.setStyleSheet("""
            QLabel {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 5px;
                color: #e0e0e0;
            }
        """)
        auto_save_dir_layout.addWidget(self.auto_save_dir_label, 1)
        self.browse_auto_save_btn = PyPushButton(
            text="Select...",
            radius=4,
            color="#ffffff",
            bg_color="#2196F3",
            bg_color_hover="#1976D2",
            bg_color_pressed="#1565C0",
            text_color="#ffffff",
            text_hover_color="#ffffff",
            border_color="#2196F3",
            border_hover="#1976D2"
        )
        self.browse_auto_save_btn.setFixedWidth(70)
        self.browse_auto_save_btn.clicked.connect(self._browse_auto_save_directory)
        auto_save_dir_layout.addWidget(self.browse_auto_save_btn)
        capture_layout.addLayout(auto_save_dir_layout)

        # Dòng 3: Confidence Score, Auto Split & Classify, Recognition Visualization, Show Detection (cùng 1 hàng)
        detection_row = QHBoxLayout()

        # Confidence Score SpinBox
        self.confidence_spinbox = PySpinBox(label_text="Conf:", label_color="#ffffff")  # Confidence Score
        self.confidence_spinbox.set_range(0, 10)  # Range 0-10 (0.0 to 1.0)
        self.confidence_spinbox.set_value(8)  # Set to 0.8 (stored as 8/10 for integer spinbox)
        # self.confidence_spinbox.setFixedWidth(140)
        # Update label style to white text, non-bold as requested
        self.confidence_spinbox.set_label_style(color="#ffffff", font_size=12, font_weight="normal")
        detection_row.addWidget(self.confidence_spinbox)

        # Smart Video Splitting checkbox
        self.smart_split_checkbox = PyCheckBox(
            text="Auto Split & Classify",
            is_checked=False,
            text_color="#e0e0e0"
        )
        detection_row.addWidget(self.smart_split_checkbox)

        # Recognition Visualization checkbox
        self.recognition_visualization_checkbox = PyCheckBox(
            text="Nhận diện",
            is_checked=False,
            text_color="#e0e0e0"
        )
        self.recognition_visualization_checkbox.toggled.connect(self._on_recognition_visualization_toggled)
        detection_row.addWidget(self.recognition_visualization_checkbox)

        # Show Detection checkbox
        self.show_detection_checkbox = PyCheckBox(
            text="Show Detection",
            is_checked=True,
            text_color="#e0e0e0"
        )
        self.show_detection_checkbox.toggled.connect(self._on_show_detection_toggled)
        detection_row.addWidget(self.show_detection_checkbox)

        detection_row.addStretch()
        capture_layout.addLayout(detection_row)

        # Thêm Capture Settings vào container
        capture_container_layout.addWidget(capture_panel, 1)

        # Control buttons (horizontal compact) - Đặt bên phải Capture Settings
        button_layout = QVBoxLayout()
        button_layout.setSpacing(8)
        self.start_btn = ModernButton("Start", "#4CAF50")
        self.start_btn.clicked.connect(self.start_collection_safe)
        button_layout.addWidget(self.start_btn)
        self.stop_btn = ModernButton("Stop", "#f44336")
        self.stop_btn.clicked.connect(self.stop_collection)
        self.stop_btn.setEnabled(False)
        button_layout.addWidget(self.stop_btn)
        self.save_btn = ModernButton("Save", "#2196F3")
        self.save_btn.clicked.connect(self.save_dataset)
        self.save_btn.setEnabled(False)
        button_layout.addWidget(self.save_btn)
        self.validate_btn = ModernButton("Process Video", "#FF9800")
        self.validate_btn.clicked.connect(self.process_and_classify_video)
        self.validate_btn.setEnabled(True)
        button_layout.addWidget(self.validate_btn)

        button_layout.addStretch()
        capture_container_layout.addLayout(button_layout)

        left_layout.addWidget(capture_container)

        # Category management (compact)
        category_panel = QGroupBox("Category")
        category_layout = QHBoxLayout(category_panel)
        self.category_combo = PyComboBox(
            label_text="",
            options=['default', 'training', 'testing', 'validation', 'web_video'],
            label_color="#e0e0e0"
        )
        category_layout.addWidget(self.category_combo, 1)
        self.add_category_btn = PyPushButton(
            text="Add",
            radius=4,
            color="#ffffff",
            bg_color="#2196F3",
            bg_color_hover="#1976D2",
            bg_color_pressed="#1565C0",
            text_color="#ffffff",
            text_hover_color="#ffffff",
            border_color="#2196F3",
            border_hover="#1976D2"
        )
        self.add_category_btn.clicked.connect(self.add_new_category)
        category_layout.addWidget(self.add_category_btn)
        left_layout.addWidget(category_panel)

        # Quality preset panel (compact)
        quality_panel = QGroupBox("Chất lượng Training")
        quality_layout = QVBoxLayout(quality_panel)

        # Quality preset combo
        self.quality_preset_combo = PyComboBox(
            label_text="Chất lượng:",
            options=["High (1000+ frames)", "Medium (500 frames)", "Low (300 frames)", "Custom"],
            label_color="#e0e0e0"
        )
        quality_layout.addWidget(self.quality_preset_combo)
        self.quality_preset_combo.combo_box.currentTextChanged.connect(self._on_quality_preset_changed)

        left_layout.addWidget(quality_panel)

        left_layout.addStretch()
        settings_layout.addWidget(left_col, 1)

        # === CỘT GIỮA: Data Collection & Processing ===
        middle_col = QFrame()
        middle_col.setObjectName("settingsMiddleCol")
        middle_col.setAttribute(Qt.WA_StyledBackground, True)
        middle_col.setStyleSheet("""
            #settingsMiddleCol {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 8px;
            }
        """)
        middle_layout = QVBoxLayout(middle_col)
        middle_layout.setContentsMargins(12, 12, 12, 12)
        middle_layout.setSpacing(8)

        # Aspect ratio and size (compact) - Xóa Data Collection Method - Tất cả trên 1 hàng
        scaling_panel = QGroupBox("Aspect Ratio & Size")
        scaling_layout = QHBoxLayout(scaling_panel)

        # Ratio
        self.aspect_ratio_combo = PyComboBox(
            label_text="Ratio:",
            options=["1:1", "3:2", "16:9", "4:3", "3:4"],
            label_color="#e0e0e0"
        )
        # Set current text
        combo_index = self.aspect_ratio_combo.combo_box.findText("16:9")
        if combo_index >= 0:
            self.aspect_ratio_combo.combo_box.setCurrentIndex(combo_index)
        scaling_layout.addWidget(self.aspect_ratio_combo)

        # Width
        self.width_spinbox_widget = PySpinBox("Width:", "#e0e0e0", "800", width=130, spinbox_width=80,
                                              spinbox_height=30)
        self.width_spinbox_widget.set_range(64, 1920)
        self.width_spinbox_widget.set_value(800)
        scaling_layout.addWidget(self.width_spinbox_widget)
        self.width_spinbox = self.width_spinbox_widget.spin_box

        # Height
        self.height_spinbox_widget = PySpinBox("Height:", "#e0e0e0", "533", width=130, spinbox_width=80,
                                               spinbox_height=30)
        self.height_spinbox_widget.set_range(64, 1080)
        self.height_spinbox_widget.set_value(533)
        self.height_spinbox_widget.spin_box.setReadOnly(True)
        self.height_spinbox_widget.spin_box.setStyleSheet("""
            QSpinBox {
                background-color: #1e1e1e;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 4px;
                color: #888888;
            }
        """)
        scaling_layout.addWidget(self.height_spinbox_widget)
        self.height_spinbox = self.height_spinbox_widget.spin_box

        scaling_layout.addStretch()

        self._width_spinbox = self.width_spinbox
        self._height_spinbox = self.height_spinbox
        self._aspect_ratio_combo = self.aspect_ratio_combo.combo_box
        self.aspect_ratio_combo.combo_box.currentTextChanged.connect(self._update_aspect_ratio)
        self.width_spinbox.valueChanged.connect(self._update_aspect_ratio)
        QTimer.singleShot(100, self._update_aspect_ratio)
        middle_layout.addWidget(scaling_panel)

        # Color conversion
        color_conv_panel = QGroupBox("Color Conversion")
        color_conv_layout = QVBoxLayout(color_conv_panel)
        self.color_conv_combo = PyComboBox(
            label_text="",
            options=["BGR to Gray", "BGR to RGB", "BGR to HSV", "None"],
            label_color="#e0e0e0"
        )
        self.color_conv_combo.combo_box.currentTextChanged.connect(self._update_color_conversion)
        color_conv_layout.addWidget(self.color_conv_combo)
        middle_layout.addWidget(color_conv_panel)

        # Canny edge detection (compact)
        canny_panel = QGroupBox("Edge Detection")
        canny_layout = QVBoxLayout(canny_panel)
        self.custom_canny_checkbox = PyCheckBox("Enable Canny")
        self.custom_canny_checkbox.setChecked(False)
        self.custom_canny_checkbox.toggled.connect(self._update_canny_enabled)
        canny_layout.addWidget(self.custom_canny_checkbox)

        # Low threshold
        low_row = QHBoxLayout()
        low_row.addWidget(QLabel("Low:"))
        self.canny_low_slider = PySlider(
            margin=8,
            bg_size=4,
            bg_radius=4,
            handle_margin=-3,
            handle_size=22,
            handle_radius=11
        )
        self.canny_low_slider.setOrientation(Qt.Horizontal)
        self.canny_low_slider.setMinimum(0)
        self.canny_low_slider.setMaximum(500)
        self.canny_low_slider.setValue(119)
        self.canny_low_label = QLabel("119")
        self.canny_low_slider.valueChanged.connect(lambda val: self.canny_low_label.setText(str(val)))
        self.canny_low_slider.valueChanged.connect(self._update_canny_low)
        low_row.addWidget(self.canny_low_slider, 1)
        low_row.addWidget(self.canny_low_label)
        canny_layout.addLayout(low_row)

        # High threshold
        high_row = QHBoxLayout()
        high_row.addWidget(QLabel("High:"))
        self.canny_high_slider = PySlider(
            margin=8,
            bg_size=4,
            bg_radius=4,
            handle_margin=-3,
            handle_size=22,
            handle_radius=11
        )
        self.canny_high_slider.setOrientation(Qt.Horizontal)
        self.canny_high_slider.setMinimum(0)
        self.canny_high_slider.setMaximum(500)
        self.canny_high_slider.setValue(250)
        self.canny_high_label = QLabel("250")
        self.canny_high_slider.valueChanged.connect(lambda val: self.canny_high_label.setText(str(val)))
        self.canny_high_slider.valueChanged.connect(self._update_canny_high)
        high_row.addWidget(self.canny_high_slider, 1)
        high_row.addWidget(self.canny_high_label)
        canny_layout.addLayout(high_row)
        middle_layout.addWidget(canny_panel)

        # Preprocessing options - Sắp xếp thành 1 hàng
        preprocessing_panel = QGroupBox("Preprocessing")
        preprocessing_layout = QHBoxLayout(preprocessing_panel)
        self.preprocessing_checkbox = PyCheckBox("Enable preprocessing")
        self.preprocessing_checkbox.setChecked(True)
        self.preprocessing_checkbox.toggled.connect(self._update_preprocessing_enabled)
        preprocessing_layout.addWidget(self.preprocessing_checkbox)
        self.hsv_checkbox = PyCheckBox("HSV threshold")
        self.hsv_checkbox.toggled.connect(self._update_hsv_enabled)
        preprocessing_layout.addWidget(self.hsv_checkbox)
        self.canny_checkbox = PyCheckBox("Edge detection")
        self.canny_checkbox.toggled.connect(self._update_canny_edge_enabled)
        preprocessing_layout.addWidget(self.canny_checkbox)
        preprocessing_layout.addStretch()
        middle_layout.addWidget(preprocessing_panel)

        middle_layout.addStretch()
        settings_layout.addWidget(middle_col, 1)

        # === CỘT PHẢI: HSV Settings & Statistics ===
        right_col = QFrame()
        right_col.setObjectName("settingsRightCol")
        right_col.setAttribute(Qt.WA_StyledBackground, True)
        right_col.setStyleSheet("""
            #settingsRightCol {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 8px;
            }
        """)
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(8)

        # HSV settings (compact)
        hsv_panel = QGroupBox("HSV Settings")
        hsv_layout = QVBoxLayout(hsv_panel)

        # Lower H
        h_row = QHBoxLayout()
        h_row.addWidget(QLabel("Lower H:"))
        self.lower_h_slider = PySlider(
            margin=8,
            bg_size=4,
            bg_radius=4,
            handle_margin=-3,
            handle_size=22,
            handle_radius=11
        )
        self.lower_h_slider.setOrientation(Qt.Horizontal)
        self.lower_h_slider.setMinimum(0)
        self.lower_h_slider.setMaximum(180)
        self.lower_h_slider.setValue(0)
        self.lower_h_label = QLabel("0")
        self.lower_h_slider.valueChanged.connect(lambda val: self.lower_h_label.setText(str(val)))
        self.lower_h_slider.valueChanged.connect(self._update_hsv_lower_h)
        h_row.addWidget(self.lower_h_slider, 1)
        h_row.addWidget(self.lower_h_label)
        hsv_layout.addLayout(h_row)

        # Lower S
        s_row = QHBoxLayout()
        s_row.addWidget(QLabel("Lower S:"))
        self.lower_s_slider = PySlider(
            margin=8,
            bg_size=4,
            bg_radius=4,
            handle_margin=-3,
            handle_size=22,
            handle_radius=11
        )
        self.lower_s_slider.setOrientation(Qt.Horizontal)
        self.lower_s_slider.setMinimum(0)
        self.lower_s_slider.setMaximum(255)
        self.lower_s_slider.setValue(50)
        self.lower_s_label = QLabel("50")
        self.lower_s_slider.valueChanged.connect(lambda val: self.lower_s_label.setText(str(val)))
        self.lower_s_slider.valueChanged.connect(self._update_hsv_lower_s)
        s_row.addWidget(self.lower_s_slider, 1)
        s_row.addWidget(self.lower_s_label)
        hsv_layout.addLayout(s_row)

        # Lower V
        v_row = QHBoxLayout()
        v_row.addWidget(QLabel("Lower V:"))
        self.lower_v_slider = PySlider(
            margin=8,
            bg_size=4,
            bg_radius=4,
            handle_margin=-3,
            handle_size=22,
            handle_radius=11
        )
        self.lower_v_slider.setOrientation(Qt.Horizontal)
        self.lower_v_slider.setMinimum(0)
        self.lower_v_slider.setMaximum(255)
        self.lower_v_slider.setValue(50)
        self.lower_v_label = QLabel("50")
        self.lower_v_slider.valueChanged.connect(lambda val: self.lower_v_label.setText(str(val)))
        self.lower_v_slider.valueChanged.connect(self._update_hsv_lower_v)
        v_row.addWidget(self.lower_v_slider, 1)
        v_row.addWidget(self.lower_v_label)
        hsv_layout.addLayout(v_row)
        right_layout.addWidget(hsv_panel)

        # Export Format Settings
        export_panel = QGroupBox("Export Format Settings")
        export_layout = QGridLayout(export_panel)
        export_layout.setSpacing(8)
        export_layout.setColumnStretch(1, 1)

        # Lưu reference để sử dụng trong _on_export_type_changed
        self.export_panel = export_panel
        self.export_layout = export_layout

        row = 0

        # Export Type Selection (Image/Video) - Row 0, spans 2 columns
        export_layout.addWidget(QLabel("Export Type:"), row, 0)
        export_type_widget = QWidget()
        export_type_layout = QHBoxLayout(export_type_widget)
        export_type_layout.setContentsMargins(0, 0, 0, 0)
        export_type_layout.setSpacing(10)

        self.export_image_radio = PyRadioToggle(
            width=40,
            bg_color="#333333",
            circle_color="#DDD",
            active_color="#4CAF50",
            border_color="#FFF",
            border_thickness=0.5,
            border_radius=10
        )
        export_type_layout.addWidget(QLabel("Image"))
        export_type_layout.addWidget(self.export_image_radio)

        self.export_video_radio = PyRadioToggle(
            width=40,
            bg_color="#333333",
            circle_color="#DDD",
            active_color="#2196F3",
            border_color="#FFF",
            border_thickness=0.5,
            border_radius=10
        )
        export_type_layout.addWidget(QLabel("Video"))
        export_type_layout.addWidget(self.export_video_radio)
        export_type_layout.addStretch()

        # Set default to Image
        self.export_image_radio.setChecked(True)
        self.export_video_radio.setChecked(False)

        # Connect signals to toggle visibility
        self.export_image_radio.toggled.connect(self._on_export_type_changed)
        self.export_video_radio.toggled.connect(self._on_export_type_changed)

        export_layout.addWidget(export_type_widget, row, 1)
        row += 1

        # Image Format Section (visible by default) - Row 1
        self.image_format_label = QLabel("Image Format:")
        export_layout.addWidget(self.image_format_label, row, 0)
        self.image_format_combo = PyComboBox(
            label_text="",
            options=["JPG", "PNG"],
            label_color="#e0e0e0",
            parent=export_panel
        )
        self.image_format_combo.combo_box.setCurrentText("JPG")
        self.image_format_combo.setFixedWidth(100)
        export_layout.addWidget(self.image_format_combo, row, 1)
        self.image_format_row = row
        row += 1

        # Video Format Section (hidden by default) - Row 2
        self.video_format_label = QLabel("Video Format:")
        export_layout.addWidget(self.video_format_label, row, 0)
        self.video_format_combo = PyComboBox(
            label_text="",
            options=["MP4"],
            label_color="#e0e0e0",
            parent=export_panel
        )
        self.video_format_combo.combo_box.setCurrentText("MP4")
        self.video_format_combo.setFixedWidth(100)
        export_layout.addWidget(self.video_format_combo, row, 1)
        self.video_format_combo.setVisible(False)
        self.video_format_label.setVisible(False)  # Hide label
        self.video_format_row = row
        row += 1

        # Video Codec - Row 3
        self.codec_label = QLabel("Codec:")
        export_layout.addWidget(self.codec_label, row, 0)
        self.video_codec_combo = PyComboBox(
            label_text="",
            options=["H.264", "MJPEG"],
            label_color="#e0e0e0",
            parent=export_panel
        )
        self.video_codec_combo.combo_box.setCurrentText("H.264")
        self.video_codec_combo.setFixedWidth(100)
        export_layout.addWidget(self.video_codec_combo, row, 1)
        self.video_codec_combo.setVisible(False)
        self.codec_label.setVisible(False)  # Hide label
        self.codec_row = row
        row += 1

        # Video FPS - Row 4
        self.video_fps_label = QLabel("Video FPS:")
        export_layout.addWidget(self.video_fps_label, row, 0)
        self.video_fps_spinbox = PySpinBox("", "#e0e0e0", "30", width=100, spinbox_width=70, spinbox_height=30)
        self.video_fps_spinbox.set_range(1, 60)
        self.video_fps_spinbox.set_value(30)
        export_layout.addWidget(self.video_fps_spinbox, row, 1)
        self.video_fps_spinbox.setVisible(False)
        self.video_fps_label.setVisible(False)  # Hide label
        self.video_fps_row = row
        row += 1

        # Keep Original Playback Speed - Row 5 (moved from CRF)
        self.keep_original_speed_label = QLabel("Keep Original Speed:")
        export_layout.addWidget(self.keep_original_speed_label, row, 0)
        self.keep_original_speed_checkbox = PyCheckBox("Use Original Video FPS")
        self.keep_original_speed_checkbox.setChecked(True)
        export_layout.addWidget(self.keep_original_speed_checkbox, row, 1)
        self.keep_original_speed_checkbox.setVisible(False)
        self.keep_original_speed_label.setVisible(False)  # Hide label
        self.keep_original_speed_row = row
        row += 1

        # CRF (for H.264) - Row 6 (moved down)
        self.crf_label = QLabel("CRF (H.264):")
        export_layout.addWidget(self.crf_label, row, 0)
        self.crf_widget = QWidget()
        crf_layout = QHBoxLayout(self.crf_widget)
        crf_layout.setContentsMargins(0, 0, 0, 0)
        crf_layout.setSpacing(5)
        self.crf_spinbox = PySpinBox("", "#e0e0e0", "22", width=100, spinbox_width=70, spinbox_height=30)
        self.crf_spinbox.set_range(18, 32)
        self.crf_spinbox.set_value(22)
        self.crf_spinbox.setToolTip("CRF 18-23: Chất lượng tốt\nCRF 28+: Dung lượng nhỏ")
        crf_layout.addWidget(self.crf_spinbox)
        crf_label = QLabel("(18-23 tốt, 28+ nhỏ)")
        crf_label.setStyleSheet("color: #888888; font-size: 10px;")
        crf_layout.addWidget(crf_label)
        crf_layout.addStretch()
        export_layout.addWidget(self.crf_widget, row, 1)
        self.crf_widget.setVisible(False)
        self.crf_label.setVisible(False)  # Hide label
        self.crf_row = row
        row += 1

        # Preset (for H.264) - Row 7 (moved down)
        self.preset_label = QLabel("Preset (H.264):")
        export_layout.addWidget(self.preset_label, row, 0)
        self.video_preset_combo = PyComboBox(
            label_text="",
            options=["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"],
            label_color="#e0e0e0",
            parent=export_panel
        )
        self.video_preset_combo.combo_box.setCurrentText("medium")
        self.video_preset_combo.setFixedWidth(100)
        export_layout.addWidget(self.video_preset_combo, row, 1)
        self.video_preset_combo.setVisible(False)
        self.preset_label.setVisible(False)  # Hide label
        self.preset_row = row
        row += 1

        # Video Resolution - Row 8 (moved down)
        self.resolution_label = QLabel("Video Resolution:")
        export_layout.addWidget(self.resolution_label, row, 0)
        self.video_resolution_combo = PyComboBox(
            label_text="",
            options=["640x640", "416x416", "720p (1280x720)", "480p (854x480)", "360p (640x360)", "Custom"],
            label_color="#e0e0e0",
            parent=export_panel
        )
        self.video_resolution_combo.combo_box.setCurrentText("640x640")
        self.video_resolution_combo.setFixedWidth(150)
        export_layout.addWidget(self.video_resolution_combo, row, 1)
        self.video_resolution_combo.setVisible(False)
        self.resolution_label.setVisible(False)  # Hide label
        self.resolution_row = row
        row += 1

        # Custom Resolution (only visible when "Custom" is selected) - Row 9 (moved down)
        self.custom_res_label = QLabel("Custom WxH:")
        export_layout.addWidget(self.custom_res_label, row, 0)
        self.custom_res_widget = QWidget()
        custom_res_layout = QHBoxLayout(self.custom_res_widget)
        custom_res_layout.setContentsMargins(0, 0, 0, 0)
        custom_res_layout.setSpacing(5)
        self.video_custom_width_spinbox = PySpinBox("", "#e0e0e0", "640", width=80, spinbox_width=60, spinbox_height=30)
        self.video_custom_width_spinbox.set_range(64, 4096)
        self.video_custom_width_spinbox.set_value(640)
        custom_res_layout.addWidget(self.video_custom_width_spinbox)
        custom_res_layout.addWidget(QLabel("x"))
        self.video_custom_height_spinbox = PySpinBox("", "#e0e0e0", "640", width=80, spinbox_width=60,
                                                     spinbox_height=30)
        self.video_custom_height_spinbox.set_range(64, 4096)
        self.video_custom_height_spinbox.set_value(640)
        custom_res_layout.addWidget(self.video_custom_height_spinbox)
        custom_res_layout.addStretch()
        export_layout.addWidget(self.custom_res_widget, row, 1)
        self.custom_res_widget.setVisible(False)
        self.custom_res_label.setVisible(False)  # Hide label
        self.custom_res_row = row

        # Connect signal for custom resolution visibility
        self.video_resolution_combo.combo_box.currentTextChanged.connect(
            lambda text: self._update_custom_resolution_visibility(text)
        )

        right_layout.addWidget(export_panel)

        # Statistics display
        stats_panel = QGroupBox("Statistics")
        self.stats_text = QTextEdit()
        self.stats_text.setMaximumHeight(200)
        self.stats_text.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                border: 1px solid #444444;
                border-radius: 6px;
                color: #e0e0e0;
                font-family: Consolas, 'Courier New', monospace;
                font-size: 11px;
            }
        """)
        self.stats_text.setReadOnly(True)
        stats_panel_layout = QVBoxLayout(stats_panel)
        stats_panel_layout.addWidget(self.stats_text)
        right_layout.addWidget(stats_panel, 1)

        right_layout.addStretch()
        settings_layout.addWidget(right_col, 1)

        # Set container to scroll area
        scroll_area.setWidget(settings_container)

        # Tạo wrapper widget với collapse button và settings panel
        settings_wrapper = QWidget()
        settings_wrapper.setStyleSheet("""
            QWidget {
                background-color: #1e1e1e;
            }
        """)
        settings_wrapper_layout = QVBoxLayout(settings_wrapper)
        settings_wrapper_layout.setContentsMargins(0, 0, 0, 0)
        settings_wrapper_layout.setSpacing(0)

        # Tạo header với collapse button
        settings_header = QWidget()
        settings_header.setFixedHeight(35)
        settings_header.setStyleSheet("""
            QWidget {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-bottom: none;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
            }
        """)
        header_layout = QHBoxLayout(settings_header)
        header_layout.setContentsMargins(10, 5, 10, 5)
        header_layout.setSpacing(10)

        # Label "Settings"
        settings_title = QLabel("Settings")
        settings_title.setStyleSheet("""
            QLabel {
                color: #e0e0e0;
                font-size: 14px;
                font-weight: bold;
            }
        """)
        header_layout.addWidget(settings_title)
        header_layout.addStretch()

        # Collapse button với icon (ưu tiên resources/icons cho EXE)
        up_icon_path = Functions.set_svg_icon("up.svg")
        down_icon_path = Functions.set_svg_icon("down.svg")

        # Fallback: sử dụng thư mục 'icon' cũ nếu cần (khi chạy dev)
        if not up_icon_path or not os.path.exists(up_icon_path):
            candidate = os.path.join(os.getcwd(), "icon", "up.svg")
            if os.path.exists(candidate):
                up_icon_path = candidate
            else:
                up_icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon", "up.svg")
        if not down_icon_path or not os.path.exists(down_icon_path):
            candidate = os.path.join(os.getcwd(), "icon", "down.svg")
            if os.path.exists(candidate):
                down_icon_path = candidate
            else:
                down_icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon", "down.svg")

        self.settings_collapse_btn = PyIconButton(
            icon_path=up_icon_path,
            parent=self,
            app_parent=self,
            tooltip_text="Ẩn/Hiện Settings",
            btn_id="settings_collapse_btn",
            width=30,
            height=30,
            radius=4,
            bg_color="#343b48",
            bg_color_hover="#3c4454",
            bg_color_pressed="#2c313c",
            icon_color="#c3ccdf",
            icon_color_hover="#dce1ec",
            icon_color_pressed="#edf0f5"
        )
        self.settings_collapse_btn.clicked.connect(self._toggle_settings_panel)
        header_layout.addWidget(self.settings_collapse_btn)

        settings_wrapper_layout.addWidget(settings_header)

        # Settings panel container với animation support
        self.settings_panel_container = QWidget()
        self.settings_panel_container.setStyleSheet("""
            QWidget {
                background-color: #1e1e1e;
            }
        """)
        panel_container_layout = QVBoxLayout(self.settings_panel_container)
        panel_container_layout.setContentsMargins(0, 0, 0, 0)
        panel_container_layout.setSpacing(0)
        panel_container_layout.addWidget(scroll_area)

        # Lưu chiều cao ban đầu và state
        self.settings_panel_expanded_height = None
        self.settings_panel_collapsed = False
        self.settings_animation = None

        settings_wrapper_layout.addWidget(self.settings_panel_container)

        # Store settings wrapper và các references cần thiết
        self.settings_panel = settings_wrapper
        self.settings_scroll_area = scroll_area
        self.settings_up_icon = up_icon_path if os.path.exists(up_icon_path) else None
        self.settings_down_icon = down_icon_path if os.path.exists(down_icon_path) else None

        # Initialize config
        self.config['data_collection_method'] = 'opencv'
        self.config['aspect_ratio'] = '16:9'
        self.config['target_width'] = 800
        self.config['target_height'] = 533

    def setup_collection_tab(self):
        """Thiết lập tab điều khiển thu thập - MỞ RỘNG HỖ TRỢ WEB"""
        collection_widget = QWidget()
        layout = QVBoxLayout(collection_widget)

        # Main splitter
        splitter = PySplitter(Qt.Horizontal)
        layout.addWidget(splitter)

        # Left panel - Controls
        left_panel = QFrame()
        left_panel.setObjectName("leftPanel")
        left_panel.setAttribute(Qt.WA_StyledBackground, True)
        left_panel.setStyleSheet("""
            #leftPanel {
                background-color: #1f1f1f;
                border: 2px solid #444444;
                border-radius: 12px;
            }
        """)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(12, 12, 12, 12)

        # Collection mode selection - MỞ RỘNG HỖ TRỢ WEB
        mode_panel = QGroupBox("Collection Mode")
        mode_layout = QGridLayout(mode_panel)  # Thay đổi từ QVBoxLayout sang QGridLayout

        self.screen_radio = QRadioButton("Screen Capture")
        self.camera_radio = QRadioButton("Camera")
        self.video_radio = QRadioButton("Video")
        self.web_radio = QRadioButton("Website")  # NEW

        # Create button group for exclusive selection
        self.mode_group = QButtonGroup()
        self.mode_group.addButton(self.screen_radio, 1)
        self.mode_group.addButton(self.camera_radio, 2)
        self.mode_group.addButton(self.video_radio, 3)
        self.mode_group.addButton(self.web_radio, 4)

        # Connect mode changes
        self.screen_radio.toggled.connect(self._on_mode_changed)
        self.camera_radio.toggled.connect(self._on_mode_changed)
        self.video_radio.toggled.connect(self._on_mode_changed)
        self.web_radio.toggled.connect(self._on_mode_changed)  # NEW

        self.screen_radio.setChecked(True)

        # Sắp xếp các radio button theo dạng lưới 2x2
        mode_layout.addWidget(self.screen_radio, 0, 0)  # Hàng 0, Cột 0
        mode_layout.addWidget(self.camera_radio, 0, 1)  # Hàng 0, Cột 1
        mode_layout.addWidget(self.video_radio, 1, 0)  # Hàng 1, Cột 0
        mode_layout.addWidget(self.web_radio, 1, 1)  # Hàng 1, Cột 1

        left_layout.addWidget(mode_panel)

        # Web video selection panel (NEW)
        self.web_panel = QGroupBox("Website Selection")
        web_panel_layout = QVBoxLayout(self.web_panel)

        web_url_layout = QHBoxLayout()
        web_url_layout.addWidget(QLabel("Video URL:"))

        self.web_url_label = QLabel("Default video")
        self.web_url_label.setWordWrap(True)
        self.web_url_label.setStyleSheet("""
            QLabel {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 5px;
                color: white;
            }
        """)
        web_url_layout.addWidget(self.web_url_label, 1)

        self.load_web_btn = QPushButton("Load...")
        self.load_web_btn.clicked.connect(self._load_web_video)
        web_url_layout.addWidget(self.load_web_btn)

        web_panel_layout.addLayout(web_url_layout)

        self.web_panel.setVisible(False)  # Initially hidden
        left_layout.addWidget(self.web_panel)

        # Video file selection panel
        self.video_panel = QGroupBox("Lựa chọn video")
        video_panel_layout = QVBoxLayout(self.video_panel)

        video_file_layout = QHBoxLayout()
        video_file_layout.addWidget(QLabel("Video File:"))

        self.video_file_label = QLabel("Không có video được chọn")
        self.video_file_label.setWordWrap(True)
        self.video_file_label.setStyleSheet("""
            QLabel {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 5px;
                color: white;
            }
        """)
        video_file_layout.addWidget(self.video_file_label, 1)

        self.browse_video_btn = QPushButton("Browse...")
        self.browse_video_btn.clicked.connect(self._browse_video_file)
        video_file_layout.addWidget(self.browse_video_btn)

        video_panel_layout.addLayout(video_file_layout)

        self.video_panel.setVisible(False)  # Initially hidden
        left_layout.addWidget(self.video_panel)

        # Capture settings
        try:
            print("🚀 Creating capture_panel...")
            capture_panel = QGroupBox("Settings Screen")
            capture_layout = QGridLayout(capture_panel)
            capture_layout.setHorizontalSpacing(15)  # Thêm khoảng cách ngang
            capture_layout.setVerticalSpacing(10)  # Thêm khoảng cách dọc
            print("✅ capture_panel created successfully!")
        except Exception as e:
            print(f"❌ Error creating capture_panel: {e}")
            import traceback
            traceback.print_exc()
            capture_panel = None
            capture_layout = None

        # Row 0: Spin boxes (FPS, Buffer Size, Save Interval)
        if capture_layout is not None:
            try:
                print("🚀 Adding row 0 widgets to capture_layout...")
                capture_layout.addWidget(QLabel("FPS:"), 0, 0)
                self.fps_spinbox = QSpinBox()
                self.fps_spinbox.setRange(1, 30)
                self.fps_spinbox.setValue(15)
                self.fps_spinbox.setToolTip("FPS thấp để có hiệu suất cao")
                self.fps_spinbox.setFixedWidth(80)  # Cố định chiều rộng
                capture_layout.addWidget(self.fps_spinbox, 0, 1)

                # Original FPS checkbox for web video
                self.original_fps_checkbox = QCheckBox("FPS gốc")
                self.original_fps_checkbox.setChecked(False)
                self.original_fps_checkbox.setToolTip("Sử dụng FPS gốc từ video web (chỉ áp dụng cho chế độ web)")
                self.original_fps_checkbox.toggled.connect(self._on_original_fps_toggled)
                capture_layout.addWidget(self.original_fps_checkbox, 0, 2)

                capture_layout.addWidget(QLabel("Buffer Size:"), 0, 3)
                self.buffer_spinbox = QSpinBox()
                self.buffer_spinbox.setRange(10, 1000)
                self.buffer_spinbox.setValue(100)
                self.buffer_spinbox.setFixedWidth(80)  # Cố định chiều rộng
                capture_layout.addWidget(self.buffer_spinbox, 0, 4)

                capture_layout.addWidget(QLabel("Lưu frame mỗi (s):"), 0, 5)
                self.save_interval_spinbox = QDoubleSpinBox()
                self.save_interval_spinbox.setRange(0.1, 10.0)
                self.save_interval_spinbox.setValue(3.0)
                self.save_interval_spinbox.setSingleStep(0.1)
                self.save_interval_spinbox.setDecimals(1)
                self.save_interval_spinbox.setFixedWidth(80)  # Cố định chiều rộng
                self.save_interval_spinbox.setToolTip(
                    "Khoảng thời gian (giây) để lưu 1 frame\n0.1 = 10 FPS lưu, 1.0 = 1 FPS lưu, 2.0 = 0.5 FPS lưu")
                capture_layout.addWidget(self.save_interval_spinbox, 0, 6)
                print("✅ Row 0 widgets added successfully!")
            except Exception as e:
                print(f"❌ Error adding row 0 widgets: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("❌ capture_layout is None, skipping row 0 widgets")

        # Row 1: Checkboxes với khoảng cách đều
        try:
            print("🚀 Creating enable_save_interval_checkbox...")
            self.enable_save_interval_checkbox = QCheckBox("Bật lưu frame theo khoảng thời gian")
            self.enable_save_interval_checkbox.setChecked(True)
            self.enable_save_interval_checkbox.setToolTip("Nếu tắt, sẽ lưu mọi frame thu được")
            capture_layout.addWidget(self.enable_save_interval_checkbox, 1, 0, 1, 2)
            print("✅ enable_save_interval_checkbox created successfully!")

            print("🚀 Creating full_frame_recorder_checkbox...")
            self.full_frame_recorder_checkbox = QCheckBox("Full Frame Recorder")
            self.full_frame_recorder_checkbox.setChecked(False)
            self.full_frame_recorder_checkbox.setToolTip(
                "Lấy toàn bộ frame từ video nguồn, giữ FPS gốc và không giảm thông số")
            self.full_frame_recorder_checkbox.toggled.connect(self._on_full_frame_recorder_toggled)
            capture_layout.addWidget(self.full_frame_recorder_checkbox, 1, 2, 1, 2)
            print("✅ full_frame_recorder_checkbox created successfully!")
        except Exception as e:
            print(f"❌ Error creating checkboxes: {e}")
            import traceback
            traceback.print_exc()

        self.auto_save_checkbox = QCheckBox("Tự động lưu vào thư mục")
        self.auto_save_checkbox.setChecked(False)
        self.auto_save_checkbox.setToolTip("Tự động lưu frame vào thư mục category đã chọn")
        self.auto_save_checkbox.toggled.connect(self._on_auto_save_toggled)
        capture_layout.addWidget(self.auto_save_checkbox, 1, 4, 1, 1)

        self.auto_save_clean_checkbox = QCheckBox("Làm sạch thư mục")
        self.auto_save_clean_checkbox.setChecked(True)
        self.auto_save_clean_checkbox.setToolTip("Xóa tất cả file trong thư mục category trước khi bắt đầu lưu")
        capture_layout.addWidget(self.auto_save_clean_checkbox, 1, 5, 1, 1)

        # Row 2: Auto-save directory selection với margins
        auto_save_dir_layout = QHBoxLayout()
        auto_save_dir_layout.setSpacing(10)  # Khoảng cách giữa các widget trong layout
        auto_save_dir_layout.addWidget(QLabel("Thư mục lưu:"))

        self.auto_save_dir_label = QLabel("Chưa chọn thư mục")
        self.auto_save_dir_label.setWordWrap(True)
        self.auto_save_dir_label.setMinimumHeight(30)  # Chiều cao tối thiểu
        self.auto_save_dir_label.setStyleSheet("""
            QLabel {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 8px;
                color: white;
                margin: 2px;
            }
        """)
        auto_save_dir_layout.addWidget(self.auto_save_dir_label, 1)

        self.browse_auto_save_btn = QPushButton("Chọn...")
        self.browse_auto_save_btn.setFixedWidth(80)  # Cố định chiều rộng nút
        auto_save_dir_layout.addWidget(self.browse_auto_save_btn)

        # Thêm container widget với margins
        dir_container = QWidget()
        dir_container.setLayout(auto_save_dir_layout)
        dir_container.setContentsMargins(5, 5, 5, 5)  # Thêm margins xung quanh

        capture_layout.addWidget(dir_container, 2, 0, 1, 6)

        try:
            print("🚀 Adding capture_panel to left_layout...")
            if capture_panel is not None:
                left_layout.addWidget(capture_panel)
                print("✅ capture_panel added to left_layout successfully!")
            else:
                print("❌ capture_panel is None, cannot add to layout")
        except Exception as e:
            print(f"❌ Error adding capture_panel to layout: {e}")
            import traceback
            traceback.print_exc()

        # Data Collection Method - NEW
        data_collection_panel = QGroupBox("Cách thức thu thập data")
        data_collection_layout = QVBoxLayout(data_collection_panel)

        # Radio buttons for data collection method
        self.data_opencv_radio = QRadioButton("OpenCV")
        self.data_yolo8_radio = QRadioButton("Yolo8")

        # Create button group for exclusive selection
        self.data_collection_group = QButtonGroup()
        self.data_collection_group.addButton(self.data_opencv_radio, 1)
        self.data_collection_group.addButton(self.data_yolo8_radio, 2)

        # Connect changes
        self.data_opencv_radio.toggled.connect(self._on_data_collection_method_changed)
        self.data_yolo8_radio.toggled.connect(self._on_data_collection_method_changed)

        # Set default
        self.data_opencv_radio.setChecked(True)

        data_collection_layout.addWidget(self.data_opencv_radio)
        data_collection_layout.addWidget(self.data_yolo8_radio)

        # Aspect Ratio and Scaling Controls - NEW
        scaling_panel = QGroupBox("Tỷ lệ khung hình và Kích thước")
        scaling_layout = QGridLayout(scaling_panel)
        scaling_layout.setHorizontalSpacing(10)
        scaling_layout.setVerticalSpacing(5)

        # Aspect ratio selection (single row grid)
        scaling_layout.addWidget(QLabel("Tỷ lệ:"), 0, 0)
        self.aspect_ratio_combo = QComboBox()
        self.aspect_ratio_combo.addItems(["1:1", "3:2", "16:9", "4:3", "3:4"])
        self.aspect_ratio_combo.setCurrentText("16:9")  # Default to 3:2
        scaling_layout.addWidget(self.aspect_ratio_combo, 0, 1)

        scaling_layout.addWidget(QLabel("Chiều rộng (px):"), 0, 2)
        self.width_spinbox = QSpinBox()
        self.width_spinbox.setRange(64, 1920)
        self.width_spinbox.setValue(800)
        self.width_spinbox.setToolTip("Chiều rộng tính theo pixel cho ảnh xuất ra")
        scaling_layout.addWidget(self.width_spinbox, 0, 3)

        scaling_layout.addWidget(QLabel("Chiều cao (px):"), 0, 4)
        self.height_spinbox = QSpinBox()
        self.height_spinbox.setRange(64, 1080)
        self.height_spinbox.setValue(533)  # Calculated for 3:2 aspect ratio
        self.height_spinbox.setReadOnly(True)  # Read-only since it's calculated automatically
        self.height_spinbox.setStyleSheet("""
            QSpinBox {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 4px;
                color: white;
            }
            QSpinBox::up-button, QSpinBox::down-button {
                background-color: #444444;
                border: none;
                border-radius: 2px;
            }
            QSpinBox::up-button:hover, QSpinBox::down-button:hover {
                background-color: #555555;
            }
        """)
        scaling_layout.addWidget(self.height_spinbox, 0, 5)

        # Store widget references to avoid AttributeError
        self._width_spinbox = self.width_spinbox
        self._height_spinbox = self.height_spinbox
        self._aspect_ratio_combo = self.aspect_ratio_combo

        # Connect signals for aspect ratio calculation
        self.aspect_ratio_combo.currentTextChanged.connect(self._update_aspect_ratio)
        self.width_spinbox.valueChanged.connect(self._update_aspect_ratio)

        data_collection_layout.addWidget(scaling_panel)
        left_layout.addWidget(data_collection_panel)

        # Initialize config with default data collection method and aspect ratio
        self.config['data_collection_method'] = 'opencv'
        self.config['aspect_ratio'] = '3:2'
        self.config['target_width'] = 800
        self.config['target_height'] = 533

        # Initialize the aspect ratio calculation after UI is set up
        QTimer.singleShot(100, self._update_aspect_ratio)

        # Category management
        category_panel = QGroupBox("Category Management")
        category_layout = QVBoxLayout(category_panel)

        category_layout.addWidget(QLabel("Current Category:"))
        self.category_combo = QComboBox()
        self.category_combo.addItems(['default', 'training', 'testing', 'validation', 'web_video'])
        category_layout.addWidget(self.category_combo)

        self.add_category_btn = QPushButton("Add New Category")
        self.add_category_btn.clicked.connect(self.add_new_category)
        category_layout.addWidget(self.add_category_btn)

        left_layout.addWidget(category_panel)

        # Control buttons
        button_layout = QVBoxLayout()
        self.start_btn = ModernButton("Start", "#4CAF50")
        self.start_btn.clicked.connect(self.start_collection_safe)
        button_layout.addWidget(self.start_btn)

        self.stop_btn = ModernButton("Stop", "#f44336")
        self.stop_btn.clicked.connect(self.stop_collection)
        self.stop_btn.setEnabled(False)
        button_layout.addWidget(self.stop_btn)

        self.save_btn = ModernButton("Save Data", "#2196F3")
        self.save_btn.clicked.connect(self.save_dataset)
        self.save_btn.setEnabled(False)
        button_layout.addWidget(self.save_btn)

        left_layout.addLayout(button_layout)

        splitter.addWidget(left_panel)

        # Right panel - Preprocessing
        right_panel = QFrame()
        right_panel.setObjectName("rightPanel")
        right_panel.setAttribute(Qt.WA_StyledBackground, True)
        right_panel.setStyleSheet("""
            #rightPanel {
                background-color: #1f1f1f;
                border: 2px solid #444444;
                border-radius: 12px;
            }
        """)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 12, 12, 12)

        # THÊM: Color Conversion Options - NEW
        color_conv_panel = QGroupBox("Chuyển đổi màu")
        color_conv_layout = QVBoxLayout(color_conv_panel)

        self.color_conv_combo = QComboBox()
        self.color_conv_combo.addItems([
            "BGR to Gray",
            "BGR to RGB",
            "BGR to HSV",
            "None"
        ])
        color_conv_layout.addWidget(self.color_conv_combo)

        right_layout.addWidget(color_conv_panel)

        # THÊM: Custom Canny Edge Detection - NEW
        canny_panel = QGroupBox("Phát hiện cạnh")
        canny_layout = QGridLayout(canny_panel)

        self.custom_canny_checkbox = QCheckBox("Kích hoạt Canny tùy chỉnh")
        self.custom_canny_checkbox.setChecked(False)
        canny_layout.addWidget(self.custom_canny_checkbox, 0, 0, 1, 2)

        canny_layout.addWidget(QLabel("Ngưỡng thấp:"), 1, 0)
        self.canny_low_slider = QSlider(Qt.Horizontal)
        self.canny_low_slider.setRange(0, 500)
        self.canny_low_slider.setValue(119)
        self.canny_low_label = QLabel("119")
        self.canny_low_slider.valueChanged.connect(lambda val: self.canny_low_label.setText(str(val)))
        canny_layout.addWidget(self.canny_low_slider, 1, 1)
        canny_layout.addWidget(self.canny_low_label, 1, 2)

        canny_layout.addWidget(QLabel("Ngưỡng cao:"), 2, 0)
        self.canny_high_slider = QSlider(Qt.Horizontal)
        self.canny_high_slider.setRange(0, 500)
        self.canny_high_slider.setValue(250)
        self.canny_high_label = QLabel("250")
        self.canny_high_slider.valueChanged.connect(lambda val: self.canny_high_label.setText(str(val)))
        canny_layout.addWidget(self.canny_high_slider, 2, 1)
        canny_layout.addWidget(self.canny_high_label, 2, 2)

        right_layout.addWidget(canny_panel)

        # Preprocessing options
        preprocessing_panel = QGroupBox("Tùy chọn tiền xử lý")
        preprocessing_layout = QVBoxLayout(preprocessing_panel)

        self.preprocessing_checkbox = QCheckBox("Bật tiền xử lý")
        self.preprocessing_checkbox.setChecked(True)
        preprocessing_layout.addWidget(self.preprocessing_checkbox)

        self.hsv_checkbox = QCheckBox("Ngưỡng HSV")
        preprocessing_layout.addWidget(self.hsv_checkbox)

        self.canny_checkbox = QCheckBox("Phát hiện cạnh")
        preprocessing_layout.addWidget(self.canny_checkbox)

        right_layout.addWidget(preprocessing_panel)

        # HSV settings
        hsv_panel = QGroupBox("HSV Settings")
        hsv_layout = QGridLayout(hsv_panel)

        hsv_layout.addWidget(QLabel("Lower H:"), 0, 0)
        self.lower_h_slider = QSlider(Qt.Horizontal)
        self.lower_h_slider.setRange(0, 180)
        self.lower_h_slider.setValue(0)
        self.lower_h_label = QLabel("0")
        self.lower_h_slider.valueChanged.connect(lambda val: self.lower_h_label.setText(str(val)))

        h_slider_layout = QHBoxLayout()
        h_slider_layout.addWidget(self.lower_h_slider)
        h_slider_layout.addWidget(self.lower_h_label)
        hsv_layout.addLayout(h_slider_layout, 0, 1)

        hsv_layout.addWidget(QLabel("Lower S:"), 1, 0)
        self.lower_s_slider = QSlider(Qt.Horizontal)
        self.lower_s_slider.setRange(0, 255)
        self.lower_s_slider.setValue(50)
        self.lower_s_label = QLabel("50")
        self.lower_s_slider.valueChanged.connect(lambda val: self.lower_s_label.setText(str(val)))

        s_slider_layout = QHBoxLayout()
        s_slider_layout.addWidget(self.lower_s_slider)
        s_slider_layout.addWidget(self.lower_s_label)
        hsv_layout.addLayout(s_slider_layout, 1, 1)

        hsv_layout.addWidget(QLabel("Lower V:"), 2, 0)
        self.lower_v_slider = QSlider(Qt.Horizontal)
        self.lower_v_slider.setRange(0, 255)
        self.lower_v_slider.setValue(50)
        self.lower_v_label = QLabel("50")
        self.lower_v_slider.valueChanged.connect(lambda val: self.lower_v_label.setText(str(val)))

        v_slider_layout = QHBoxLayout()
        v_slider_layout.addWidget(self.lower_v_slider)
        v_slider_layout.addWidget(self.lower_v_label)
        hsv_layout.addLayout(v_slider_layout, 2, 1)

        right_layout.addWidget(hsv_panel)

        # Statistics display
        stats_panel = QGroupBox("Statistics")
        self.stats_text = QTextEdit()
        self.stats_text.setMaximumHeight(200)
        self.stats_text.setStyleSheet("""
            QTextEdit {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 6px;
                color: #e0e0e0;
                font-family: Consolas, 'Courier New', monospace;
                font-size: 12px;
            }
        """)
        self.stats_text.setReadOnly(True)
        stats_panel_layout = QVBoxLayout(stats_panel)
        stats_panel_layout.addWidget(self.stats_text)

        right_layout.addWidget(stats_panel, 1)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)

        self.tab_widget.addTab(collection_widget, "Thiết lập")

    def setup_styling(self):
        """Thiết lập styling chung - Dark theme"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
                color: #e0e0e0;
            }
            QGroupBox {
                font-weight: bold;
                font-size: 13px;
                color: #e0e0e0;
                border: 1px solid #444444;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: #2a2a2a;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 8px;
                background-color: #2a2a2a;
                color: #00bcd4;
            }
            QCheckBox {
                color: #e0e0e0;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 3px;
                border: 1px solid #555555;
                background-color: #333333;
            }
            QCheckBox::indicator:checked {
                background-color: #00bcd4;
                border-color: #00bcd4;
            }
            QCheckBox::indicator:hover {
                border-color: #00bcd4;
            }
            QRadioButton {
                color: #e0e0e0;
            }
            QRadioButton::indicator {
                width: 18px;
                height: 18px;
                border-radius: 9px;
                border: 2px solid #555555;
                background-color: #333333;
            }
            QRadioButton::indicator:checked {
                background-color: #00bcd4;
                border-color: #00bcd4;
            }
            QRadioButton::indicator:hover {
                border-color: #00bcd4;
            }
            QLabel {
                color: #e0e0e0;
            }
            QPushButton {
                background-color: #333333;
                border: 1px solid #555555;
                border-radius: 4px;
                padding: 6px 12px;
                color: #e0e0e0;
            }
            QPushButton:hover {
                background-color: #444444;
                border-color: #00bcd4;
            }
            QPushButton:pressed {
                background-color: #222222;
            }
            QSpinBox, QDoubleSpinBox {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 4px;
                color: #e0e0e0;
            }
            QSpinBox:hover, QDoubleSpinBox:hover {
                border-color: #00bcd4;
            }
            QComboBox {
                background-color: #2a2a2a;
                border: 1px solid #444444;
                border-radius: 4px;
                padding: 4px;
                color: #e0e0e0;
            }
            QComboBox:hover {
                border-color: #00bcd4;
            }
            QComboBox::drop-down {
                border: none;
            }
            QSlider::groove:horizontal {
                border: 1px solid #444444;
                height: 6px;
                background: #333333;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #00bcd4;
                border: 1px solid #0097a7;
                width: 16px;
                margin: -5px 0;
                border-radius: 8px;
            }
            QSlider::handle:horizontal:hover {
                background: #0097a7;
            }
            QScrollArea {
                background-color: #1e1e1e;
                border: none;
            }
            QScrollBar:vertical {
                background-color: #2a2a2a;
                width: 12px;
                border: none;
            }
            QScrollBar::handle:vertical {
                background-color: #555555;
                border-radius: 6px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #666666;
            }
        """)

    def add_new_category(self):
        """Thêm category mới"""
        from PySide6.QtWidgets import QInputDialog
        category, ok = QInputDialog.getText(self, "Thêm danh mục", "Nhập tên danh mục:")
        if ok and category:
            self.category_combo.combo_box.addItem(category)
            self.category_combo.combo_box.setCurrentText(category)

    def _on_auto_save_toggled(self, enabled):
        """Xử lý khi toggle auto-save"""
        self.auto_save_clean_checkbox.setEnabled(enabled)
        self.browse_auto_save_btn.setEnabled(enabled)

        if enabled and not self.auto_save_dir_label.text() or self.auto_save_dir_label.text() == "Chưa chọn thư mục":
            self._browse_auto_save_directory()

    def _on_quality_preset_changed(self, preset_text):
        """Xử lý khi thay đổi preset chất lượng"""
        if preset_text == "High (1000+ frames)":
            # High quality: save every 2 seconds, 8 FPS
            self.save_interval_spinbox.setValue(2.0)
            self.fps_spinbox.setValue(8)
            self.status_label.setText("✅ Preset High: 2s/frame, 8 FPS - Phù hợp training chất lượng cao")
        elif preset_text == "Medium (500 frames)":
            # Medium quality: save every 3 seconds, 6 FPS
            self.save_interval_spinbox.setValue(3.0)
            self.fps_spinbox.setValue(6)
            self.status_label.setText("✅ Preset Medium: 3s/frame, 6 FPS - Cân bằng chất lượng và thời gian")
        elif preset_text == "Low (300 frames)":
            # Low quality: save every 5 seconds, 4 FPS
            self.save_interval_spinbox.setValue(5.0)
            self.fps_spinbox.setValue(4)
            self.status_label.setText("✅ Preset Low: 5s/frame, 4 FPS - Nhanh, ít dữ liệu")
        elif preset_text == "Custom":
            # Custom: keep current values, allow manual adjustment
            self.status_label.setText("✅ Custom: Tùy chỉnh thủ công - Sử dụng các controls bên dưới")

    def _on_original_fps_toggled(self, enabled):
        """Xử lý khi toggle FPS gốc - chỉ áp dụng cho chế độ web"""
        # Disable/Enable FPS spinbox based on original FPS checkbox
        self.fps_spinbox.setEnabled(not enabled)

        # Only show message if web mode is active
        current_mode = 'screen' if self.screen_radio.isChecked() \
            else 'camera' if self.camera_radio.isChecked() \
            else 'video' if self.video_radio.isChecked() \
            else 'web'

        if current_mode == 'web':
            if enabled:
                self.status_label.setText("✅ Sử dụng FPS gốc từ video web")
            else:
                self.status_label.setText(f"FPS tùy chỉnh: {self.fps_spinbox.value()} FPS")

    def _on_full_frame_recorder_toggled(self, enabled):
        """Xử lý khi toggle Full Frame Recorder"""
        if enabled:
            self.status_label.setText("✅ Full Frame Recorder: Bật - Lấy toàn bộ frame gốc, giữ FPS và độ phân giải")
            # Tắt các tùy chỉnh FPS và kích thước khi bật full frame recorder
            self.fps_spinbox.setEnabled(False)
            self.width_spinbox.setEnabled(False)
            self.height_spinbox.setEnabled(False)
            self.aspect_ratio_combo.setEnabled(False)
            self.enable_save_interval_checkbox.setEnabled(False)
        else:
            self.status_label.setText("✅ Full Frame Recorder: Tắt - Sử dụng cài đặt FPS và kích thước tùy chỉnh")
            # Bật lại các tùy chỉnh khi tắt full frame recorder
            self.fps_spinbox.setEnabled(True)
            self.width_spinbox.setEnabled(True)
            self.height_spinbox.setEnabled(True)
            self.aspect_ratio_combo.setEnabled(True)
            self.enable_save_interval_checkbox.setEnabled(True)

    def _on_show_detection_toggled(self, enabled):
        """Xử lý khi toggle Show Detection checkbox"""
        if enabled:
            # Nếu Auto Split đang bật, không cho phép vẽ overlay
            if hasattr(self, 'smart_split_checkbox') and self.smart_split_checkbox.isChecked():
                self.status_label.setText("ℹ️ Auto Split đang bật - Overlay bị tắt để đảm bảo hiệu năng")
                if hasattr(self, 'visualization_widget') and self.visualization_widget:
                    self.visualization_widget.show_detections = False
                if hasattr(self, 'collection_worker') and self.collection_worker:
                    self.collection_worker.show_detections = False
                return
            self.status_label.setText("✅ Show Detection: BẬT - Hiển thị kết quả nhận diện trên video")
            # Cập nhật visualization widget
            if hasattr(self, 'visualization_widget') and self.visualization_widget:
                self.visualization_widget.show_detections = True
                print("🔍 Show Detection: ENABLED - Visualization will display detection results")
            # Cập nhật worker
            if hasattr(self, 'collection_worker') and self.collection_worker:
                self.collection_worker.show_detections = True
                print("🔍 Show Detection: ENABLED - Worker will draw detections on frames")
        else:
            self.status_label.setText("✅ Show Detection: TẮT - Ẩn kết quả nhận diện")
            # Cập nhật visualization widget
            if hasattr(self, 'visualization_widget') and self.visualization_widget:
                self.visualization_widget.show_detections = False
                print("🔍 Show Detection: DISABLED - Detection visualization hidden")
            # Cập nhật worker
            if hasattr(self, 'collection_worker') and self.collection_worker:
                self.collection_worker.show_detections = False
                print("🔍 Show Detection: DISABLED - Worker will not draw detections on frames")
                print("🔍 Show Detection: DISABLED - Detection visualization hidden")

    def _on_recognition_visualization_toggled(self, enabled):
        """Xử lý khi toggle Recognition Visualization checkbox"""
        if enabled:
            self.status_label.setText("🎯 Recognition Visualization: BẬT - Hiển thị kết quả nhận diện real-time")
            print("🎯 Recognition Visualization: ENABLED - Real-time detection display active")
            # Bật real-time detection
            if hasattr(self, 'collection_worker') and self.collection_worker:
                self.collection_worker.enable_recognition_visualization = True
                print("🔍 Real-time detection: ENABLED")
                # Nếu Auto Split bật, không vẽ overlay dù bật nhận diện
                if hasattr(self, 'smart_split_checkbox') and self.smart_split_checkbox.isChecked():
                    self.collection_worker.show_detections = False
                    if hasattr(self, 'visualization_widget') and self.visualization_widget:
                        self.visualization_widget.show_detections = False
                    self.status_label.setText("ℹ️ Auto Split đang bật - Chỉ nhận diện, không vẽ overlay")
                else:
                    # Cho phép vẽ overlay khi không ở chế độ Auto Split
                    self.collection_worker.show_detections = True
                    if hasattr(self, 'visualization_widget') and self.visualization_widget:
                        self.visualization_widget.show_detections = True
        else:
            self.status_label.setText("🎯 Recognition Visualization: TẮT - Tắt hiển thị nhận diện real-time")
            print("🎯 Recognition Visualization: DISABLED - Real-time detection display inactive")
            # Tắt real-time detection
            if hasattr(self, 'collection_worker') and self.collection_worker:
                self.collection_worker.enable_recognition_visualization = False
                print("🔍 Real-time detection: DISABLED")
                # Khi tắt hiển thị nhận diện, tắt vẽ overlay để giữ hiệu năng
                self.collection_worker.show_detections = False
            if hasattr(self, 'visualization_widget') and self.visualization_widget:
                self.visualization_widget.show_detections = False

    def _toggle_settings_panel(self):
        """Toggle ẩn/hiện settings panel với animation mượt mà"""
        try:
            if not hasattr(self, 'settings_panel_container'):
                return

            container = self.settings_panel_container

            # Lấy chiều cao ban đầu nếu chưa có
            if self.settings_panel_expanded_height is None:
                # Đợi một chút để widget được render và có size
                from PySide6.QtCore import QTimer
                QTimer.singleShot(100, lambda: self._toggle_settings_panel())
                # Lưu chiều cao hiện tại nếu có
                if container.isVisible():
                    height = container.sizeHint().height()
                    if height > 0:
                        self.settings_panel_expanded_height = height
                    else:
                        # Fallback: sử dụng giá trị mặc định
                        self.settings_panel_expanded_height = 400
                else:
                    self.settings_panel_expanded_height = 400
                return

            # Tính toán chiều cao mới và điều chỉnh stretch factor
            if self.settings_panel_collapsed:
                # Expand: hiện lại panel
                target_height = self.settings_panel_expanded_height
                new_icon = self.settings_up_icon
                self.settings_panel_collapsed = False
                print("🔽 Expanding settings panel")

                # Khôi phục stretch factor ban đầu
                if hasattr(self, 'main_layout') and hasattr(self, 'top_splitter'):
                    self.main_layout.setStretchFactor(self.top_splitter, self.top_splitter_stretch)
                    self.main_layout.setStretchFactor(self.settings_panel, self.settings_panel_stretch)
                    print(
                        f"✅ Restored stretch factors: top_splitter={self.top_splitter_stretch}, settings={self.settings_panel_stretch}")
            else:
                # Collapse: ẩn panel
                target_height = 0
                new_icon = self.settings_down_icon
                self.settings_panel_collapsed = True
                print("🔼 Collapsing settings panel")

                # Điều chỉnh stretch factor: settings = 0, top_splitter tăng lên để chiếm toàn bộ không gian
                if hasattr(self, 'main_layout') and hasattr(self, 'top_splitter'):
                    # Set settings panel stretch = 0 để không chiếm không gian
                    self.main_layout.setStretchFactor(self.settings_panel, 0)
                    # Tăng stretch factor của top_splitter để sử dụng toàn bộ không gian
                    # Tính tổng stretch factor ban đầu để phân bổ lại
                    total_stretch = self.top_splitter_stretch + self.settings_panel_stretch
                    # Top splitter sẽ chiếm toàn bộ không gian (giữ tỷ lệ tương đối)
                    new_top_stretch = total_stretch  # Hoặc có thể dùng giá trị lớn hơn
                    self.main_layout.setStretchFactor(self.top_splitter, new_top_stretch)
                    print(f"✅ Adjusted stretch factors: top_splitter={new_top_stretch}, settings=0")

            # Tạo animation với QPropertyAnimation
            from PySide6.QtCore import QPropertyAnimation, QEasingCurve
            animation = QPropertyAnimation(container, b"maximumHeight")
            animation.setDuration(300)  # 300ms cho animation mượt mà
            animation.setEasingCurve(QEasingCurve.Type.InOutQuad)

            # Lấy chiều cao hiện tại
            current_height = container.height()
            if current_height <= 0:
                # Nếu chưa có height, sử dụng expanded height hoặc 0
                current_height = self.settings_panel_expanded_height if not self.settings_panel_collapsed else 0

            # Thiết lập animation
            animation.setStartValue(current_height)
            animation.setEndValue(target_height)

            # Đồng bộ minimumHeight với maximumHeight trong quá trình animation
            def on_value_changed(value):
                container.setMinimumHeight(value)

            animation.valueChanged.connect(on_value_changed)

            # Cập nhật icon button ngay lập tức (không đợi animation)
            if new_icon:
                # Kiểm tra file tồn tại hoặc sử dụng path tương đối
                icon_path = new_icon if os.path.exists(new_icon) else new_icon
                self.settings_collapse_btn.set_icon(icon_path)

            # Khi animation hoàn thành
            def on_animation_finished():
                # Ngắt kết nối valueChanged để tránh memory leak
                try:
                    animation.valueChanged.disconnect(on_value_changed)
                except:
                    pass

                if self.settings_panel_collapsed:
                    # Collapsed: set cả min và max height về 0
                    container.setMinimumHeight(0)
                    container.setMaximumHeight(0)
                    # Ẩn scroll area để tiết kiệm tài nguyên
                    if hasattr(self, 'settings_scroll_area'):
                        self.settings_scroll_area.setVisible(False)
                    # Force layout update để phân bổ lại không gian cho top_splitter
                    if hasattr(self, 'main_layout'):
                        self.main_layout.invalidate()
                        self.main_layout.update()
                        if hasattr(self, 'top_splitter'):
                            self.top_splitter.updateGeometry()
                            # Force resize để top_splitter mở rộng
                            from PySide6.QtCore import QTimer
                            QTimer.singleShot(50, lambda: self.top_splitter.updateGeometry())
                else:
                    # Expanded: cho phép resize tự do
                    container.setMinimumHeight(0)
                    container.setMaximumHeight(16777215)  # Qt maximum value
                    # Hiện scroll area
                    if hasattr(self, 'settings_scroll_area'):
                        self.settings_scroll_area.setVisible(True)
                    # Force update để đảm bảo panel hiển thị đúng
                    container.updateGeometry()
                    if hasattr(self, 'settings_panel'):
                        self.settings_panel.updateGeometry()
                    # Force layout update để khôi phục layout ban đầu
                    if hasattr(self, 'main_layout'):
                        self.main_layout.invalidate()
                        self.main_layout.update()

            # Kết nối signal finished
            animation.finished.connect(on_animation_finished)

            # Start animation
            animation.start()

            # Force layout update ngay lập tức để layout điều chỉnh stretch factor
            if hasattr(self, 'main_layout'):
                self.main_layout.invalidate()
                self.main_layout.update()

        except Exception as e:
            print(f"❌ Error toggling settings panel: {e}")
            import traceback
            traceback.print_exc()

    def _initialize_settings_panel_height(self):
        """Khởi tạo chiều cao ban đầu của settings panel sau khi UI được render"""
        try:
            if hasattr(self, 'settings_panel_container') and self.settings_panel_expanded_height is None:
                container = self.settings_panel_container
                # Đợi widget được render và có size
                from PySide6.QtCore import QTimer
                def get_height():
                    if container.isVisible():
                        # Lấy size hint hoặc actual height
                        height = container.sizeHint().height()
                        if height <= 0:
                            # Thử lấy từ scroll area
                            if hasattr(self, 'settings_scroll_area'):
                                height = self.settings_scroll_area.sizeHint().height()

                        if height > 0:
                            self.settings_panel_expanded_height = height
                            container.setMinimumHeight(0)
                            container.setMaximumHeight(16777215)  # Qt maximum
                            print(f"✅ Settings panel height initialized: {height}px")
                        else:
                            # Sử dụng giá trị mặc định
                            self.settings_panel_expanded_height = 400
                            print(f"✅ Settings panel height set to default: 400px")
                    else:
                        # Widget chưa visible, thử lại sau
                        QTimer.singleShot(100, get_height)

                QTimer.singleShot(300, get_height)
        except Exception as e:
            print(f"⚠️ Error initializing settings panel height: {e}")
            # Set default height
            if hasattr(self, 'settings_panel_container'):
                self.settings_panel_expanded_height = 400

    def _on_confidence_changed(self, value):
        """Xử lý khi thay đổi confidence score"""
        confidence = value / 10.0  # Convert from 0-10 to 0.0-1.0
        if self.collection_worker:
            self.collection_worker.update_confidence(value)
            self.status_label.setText(f"🔧 Confidence Score: {confidence:.2f}")
            print(f"🔧 Confidence score updated to: {confidence:.2f}")
        else:
            print(f"🔧 Worker chưa được khởi tạo, confidence sẽ được áp dụng khi bắt đầu collection")
            self.status_label.setText(f"🔧 Confidence Score: {confidence:.2f} (sẽ áp dụng khi Start)")

    def _browse_auto_save_directory(self):
        """Mở dialog chọn thư mục auto-save"""
        from PySide6.QtWidgets import QFileDialog

        directory = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục lưu tự động",
            "",
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
        )

        if directory:
            self.auto_save_dir_label.setText(directory)
            self.auto_save_dir_label.setStyleSheet("""
                QLabel {
                    background-color: #1e3a5f;
                    border: 1px solid #00bcd4;
                    border-radius: 4px;
                    padding: 5px;
                    color: #00bcd4;
                }
            """)
            self.config['auto_save_directory'] = directory
            self.status_label.setText(f"Thư mục auto-save: {directory}")

    def _load_web_video(self):
        """NEW: Load web video URL với kiểm tra"""
        from PySide6.QtWidgets import QInputDialog, QMessageBox

        current_url = self.config.get('web_url', '')
        url, ok = QInputDialog.getText(self, "Website URL",
                                       "Video URL:",
                                       text=current_url)
        if ok and url:
            # Test the URL
            self.status_label.setText("Testing web URL...")
            success, message = self.test_web_url(url)

            if success:
                self.web_url_label.setText(f"✓ {url[:40]}...")
                self.web_url_label.setStyleSheet("""
                    QLabel {
                    background-color: #1e3a2e;
                    border: 1px solid #4CAF50;
                    border-radius: 4px;
                    padding: 5px;
                    color: #4CAF50;
                    }
                """)
                self.config['web_url'] = url
                self.status_label.setText(f"Web URL loaded: {message}")
            else:
                self.web_url_label.setText(f"✗ {url[:40]}...")
                self.web_url_label.setStyleSheet("""
                    QLabel {
                    background-color: #3a1e1e;
                    border: 1px solid #f44336;
                    border-radius: 4px;
                    padding: 5px;
                    color: #f44336;
                    }
                """)
                self.config['web_url'] = url
                self.status_label.setText(f"Web URL issue: {message}")
                QMessageBox.warning(self, "Web URL Warning",
                                    f"URL may not be accessible: {message}\n\nYou can still try to use it, but video may not load properly.")

            # Update web video widget
            if hasattr(self, 'web_video_widget'):
                self.web_video_widget.url_edit.setText(url)

    def setup_web_frame_bridge(self):
        """Thiết lập cầu nối để chuyển frame từ web capture đến visualization - OPTIMIZED"""
        # Timer để cập nhật frame từ web capture - TĂNG INTERVAL
        self.web_frame_timer = QTimer()
        self.web_frame_timer.timeout.connect(self._update_web_frame_to_visualization)
        self.web_frame_timer.start(200)  # Giảm xuống 200ms (5 FPS) cho smooth performance

        # Biến lưu frame web mới nhất
        self.latest_web_frame = None
        self.latest_web_category = "web_video"

        # TĂNG frame skip counter để giảm tải
        self._frame_skip_counter = 0
        self._frame_skip_interval = 6  # Tăng từ 4 lên 6

        # Local counter cho visualization
        self._viz_frame_counter = 0

    def _update_web_frame_to_visualization(self):
        """Cập nhật frame web đến visualization widget - ULTRA SMOOTH VERSION"""
        # ULTRA frame skipping để eliminate stuttering hoàn toàn
        self._frame_skip_counter += 1
        if self._frame_skip_counter < 10:  # Tăng từ 6 lên 10 (giảm xuống ~5 FPS)
            return
        self._frame_skip_counter = 0

        # Ensure visualization widget is available before updating
        if not hasattr(self, 'visualization_widget') or self.visualization_widget is None:
            return

        if (self.collection_worker and
                self.collection_worker.collection_mode == 'web' and
                self.collection_worker.web_capture and
                hasattr(self.collection_worker.web_capture, 'current_frame') and
                self.collection_worker.web_capture.current_frame is not None):

            try:
                # Lấy frame trực tiếp từ web capture
                web_frame = self.collection_worker.web_capture.current_frame

                # Đảm bảo frame hợp lệ
                if web_frame is not None and web_frame.size > 0:
                    # Sử dụng local frame counter thay vì global
                    if not hasattr(self, '_viz_frame_counter'):
                        self._viz_frame_counter = 0
                    self._viz_frame_counter += 1

                    # Cập nhật visualization với local counter
                    try:
                        self.visualization_widget.update_frame(
                            web_frame,
                            self.latest_web_category,
                            self._viz_frame_counter  # Sử dụng local counter thay vì global
                        )
                    except Exception as viz_err:
                        # Bảo vệ nếu visualization chưa sẵn sàng hoặc frame không hợp lệ
                        if not hasattr(self, '_viz_error_count'):
                            self._viz_error_count = 0
                        self._viz_error_count += 1
                        if self._viz_error_count % 50 == 0:
                            print(f"⚠️ Visualization update error ({self._viz_error_count}): {viz_err}")

                    # GIẢM debug output hơn nữa
                    if self._viz_frame_counter % 300 == 0:  # Tăng từ 180 lên 300
                        h, w = web_frame.shape[:2]
                        print(f"🔄 Visualization: {w}x{h}, Local Frame #{self._viz_frame_counter}")

            except Exception as e:
                # GIẢM tần suất in lỗi hơn nữa
                if not hasattr(self, '_viz_error_count'):
                    self._viz_error_count = 0
                self._viz_error_count += 1

                if self._viz_error_count % 100 == 0:  # Tăng từ 60 lên 100
                    print(f"⚠️ Visualization error ({self._viz_error_count}): {e}")

    def start_collection_safe(self):
        """Wrapper an toàn cho nút Start để bắt lỗi và ghi vào log.txt"""
        import logging
        try:
            logging.info("Start pressed: initializing collection (safe wrapper)")
            self.start_collection()
        except Exception as e:
            # Ghi đầy đủ traceback vào log.txt
            logging.exception("Unhandled exception during start_collection")
            # Cập nhật UI nếu có
            try:
                if hasattr(self, 'status_label') and self.status_label:
                    self.status_label.setText(f"Lỗi khi Start: {e}")
            except Exception:
                pass
            try:
                if hasattr(self, 'start_btn') and self.start_btn:
                    self.start_btn.setEnabled(True)
            except Exception:
                pass

    def start_collection(self):
        """Bắt đầu thu thập dữ liệu - MỞ RỘNG HỖ TRỢ WEB"""
        # Determine collection mode
        collection_mode = 'screen' if self.screen_radio.isChecked() \
            else 'camera' if self.camera_radio.isChecked() \
            else 'video' if self.video_radio.isChecked() \
            else 'web'  # NEW

        # OPTIMIZED FPS SETTINGS FOR TRAINING
        if collection_mode == 'web':
            # Giảm FPS thu thập nhưng giữ FPS gốc cho playback
            self.config.update({
                'target_fps': 8,  # Giảm từ 15 xuống 8
                'use_original_fps': True,  # Vẫn giữ FPS gốc cho video output
                'frame_save_interval': 3.0,  # Lưu frame mỗi 3 giây
                'frame_save_enabled': True,
                'keep_original_speed': True  # Quan trọng: giữ tốc độ gốc
            })

        # Validate video file selection for video mode
        if collection_mode == 'video':
            video_path = self.config.get('video_path', '')
            if not video_path or not os.path.exists(video_path):
                self.status_label.setText("Error: Please select a valid video file for video collection mode")
                from PySide6.QtWidgets import QMessageBox
                QMessageBox.warning(self, "Invalid Video File",
                                    "Please select a valid video file before starting collection in video mode.")
                return

            # Note: Auto split configuration will be done after collection_worker is created
            # For video mode with smart split, use the existing smart video splitting function
            if self.smart_split_checkbox.isChecked():
                self.start_smart_video_splitting(video_path)
                return

        # CẬP NHẬT QUAN TRỌNG: Thiết lập web_view cho web capture
        web_view = None
        if collection_mode == 'web' and hasattr(self, 'web_video_widget'):
            web_view = self.web_video_widget.get_web_view()

            # CRITICAL FIX: Load URL và set web_view trong main thread
            current_url = self.config.get('web_url', '')
            if current_url and web_view:
                print(f"🔧 Loading URL in main thread: {current_url}")
                web_view.load(current_url)
                print(f"✅ Web view URL loading initiated: {current_url}")

                # Set web_view cho WebCapture từ main thread để đảm bảo thread-safe
                # (WebCapture sẽ được tạo trong worker, nhưng web_view được set từ đây)
                print("🔧 Web view will be passed to WebCapture for thread-safe operation")

        # Update config with safe fallback values
        # Get aspect ratio values with safe fallback
        aspect_ratio = '3:2'
        target_width = 800
        target_height = 533

        # Try to get values from UI widgets with fallbacks
        if hasattr(self, '_aspect_ratio_combo'):
            aspect_ratio = self._aspect_ratio_combo.currentText()
        elif hasattr(self, 'aspect_ratio_combo'):
            aspect_ratio = self.aspect_ratio_combo.currentText()

        if hasattr(self, '_width_spinbox'):
            target_width = self._width_spinbox.value()
        elif hasattr(self, 'width_spinbox'):
            target_width = self.width_spinbox.value()

        if hasattr(self, '_height_spinbox'):
            target_height = self._height_spinbox.value()
        elif hasattr(self, 'height_spinbox'):
            target_height = self.height_spinbox.value()

        # Handle original FPS option for web mode
        target_fps = self.fps_spinbox.value()
        use_original_fps = False
        if collection_mode == 'web' and hasattr(self,
                                                'original_fps_checkbox') and self.original_fps_checkbox.isChecked():
            use_original_fps = True
            # Will get original FPS from video in WebCapture
            target_fps = -1  # Signal to use original FPS

        # Update config
        self.config.update({
            'collection_mode': collection_mode,
            'camera_id': 0,
            'video_path': self.config.get('video_path', ''),
            'web_url': self.config.get('web_url', ''),
            'web_view': web_view,  # Truyền web_view vào config
            'target_fps': target_fps,
            'use_original_fps': use_original_fps,  # Add flag for original FPS
            'buffer_size': self.buffer_spinbox.value(),
            'default_category': self.category_combo.combo_box.currentText(),
            'preprocessing_enabled': self.preprocessing_checkbox.isChecked(),
            'use_hsv_thresholding': self.hsv_checkbox.isChecked(),
            'use_canny_edge': self.canny_checkbox.isChecked(),
            'use_yolo_detection': getattr(self, 'yolo_checkbox', QCheckBox()).isChecked() if hasattr(self,
                                                                                                     'yolo_checkbox') else False,
            # Apply data collection method settings
            'data_collection_method': self.config.get('data_collection_method', 'opencv'),
            'opencv_image_size': self.config.get('opencv_image_size', (320, 240)),
            'yolo8_image_size': self.config.get('yolo8_image_size', 224),
            'maintain_aspect_ratio': True,  # Always maintain aspect ratio

            # Frame save interval settings
            'frame_save_interval': self.save_interval_spinbox.value(),
            'frame_save_enabled': self.enable_save_interval_checkbox.isChecked(),

            # Auto-save settings
            'auto_save_enabled': self.auto_save_checkbox.isChecked(),
            'auto_save_directory': self.config.get('auto_save_directory', ''),
            'auto_save_clean_folder': self.auto_save_clean_checkbox.isChecked(),

            # Export Format Settings
            'export_type': 'image' if (
                        hasattr(self, 'export_image_radio') and self.export_image_radio.isChecked()) else 'video',
            'image_format': self.image_format_combo.combo_box.currentText() if hasattr(self,
                                                                                       'image_format_combo') else 'JPG',
            'video_format': self.video_format_combo.combo_box.currentText() if hasattr(self,
                                                                                       'video_format_combo') else 'MP4',
            'video_codec': self.video_codec_combo.combo_box.currentText() if hasattr(self,
                                                                                     'video_codec_combo') else 'H.264',
            'video_fps': self.video_fps_spinbox.spin_box.value() if hasattr(self, 'video_fps_spinbox') else 30,
            'keep_original_speed': self.keep_original_speed_checkbox.isChecked() if hasattr(self,
                                                                                            'keep_original_speed_checkbox') else False,
            'video_crf': self.crf_spinbox.spin_box.value() if hasattr(self, 'crf_spinbox') else 22,
            'video_preset': self.video_preset_combo.combo_box.currentText() if hasattr(self,
                                                                                       'video_preset_combo') else 'medium',
            'video_resolution': self.video_resolution_combo.combo_box.currentText() if hasattr(self,
                                                                                               'video_resolution_combo') else '640x640',
            'video_custom_width': self.video_custom_width_spinbox.spin_box.value() if hasattr(self,
                                                                                              'video_custom_width_spinbox') else 640,
            'video_custom_height': self.video_custom_height_spinbox.spin_box.value() if hasattr(self,
                                                                                                'video_custom_height_spinbox') else 640,

            # Aspect ratio and sizing controls - NEW with safe fallbacks
            'aspect_ratio': aspect_ratio,
            'target_width': target_width,
            'target_height': target_height,

            # Set target_image_size based on selected method
            'target_image_size': self.config.get('target_image_size', target_height),
            'hsv_lower_h': self.lower_h_slider.value(),
            'hsv_lower_s': self.lower_s_slider.value(),
            'hsv_lower_v': self.lower_v_slider.value(),

            # Color conversion and Canny settings
            'color_conversion': self.color_conv_combo.combo_box.currentText(),
            'use_custom_canny': self.custom_canny_checkbox.isChecked(),
            'canny_low_threshold': self.canny_low_slider.value(),
            'canny_high_threshold': self.canny_high_slider.value(),
            'save_interval': self.save_interval_spinbox.value(),

            # Full Frame Recorder settings
            'full_frame_recorder_enabled': getattr(self, 'full_frame_recorder_checkbox',
                                                   None) is not None and self.full_frame_recorder_checkbox.isChecked(),
        })

        # Note: Detailed config validation will be done in DataCollectionWorker constructor

        # Create and start worker
        try:
            # Khởi tạo worker với config
            self.collection_worker = DataCollectionWorker(self.config, self.model)

            # NEW: Configure Auto Split after worker is created
            if hasattr(self, 'smart_split_checkbox') and self.smart_split_checkbox.isChecked():
                # Lấy đường dẫn từ UI label "Save Dir:" hoặc từ config
                auto_split_dir = ''

                # Ưu tiên lấy từ UI label nếu có
                if hasattr(self, 'auto_save_dir_label'):
                    label_text = self.auto_save_dir_label.text().strip()
                    # Kiểm tra xem label có chứa đường dẫn hợp lệ không
                    if label_text and label_text not in ['Not selected', 'Chưa chọn thư mục', '']:
                        auto_split_dir = label_text

                # Fallback về config nếu label chưa có hoặc không hợp lệ
                if not auto_split_dir:
                    auto_split_dir = self.config.get('auto_save_directory', '')

                # Validate đường dẫn
                if not auto_split_dir or not os.path.exists(auto_split_dir):
                    # Hiển thị cảnh báo và yêu cầu chọn thư mục
                    from PySide6.QtWidgets import QMessageBox
                    QMessageBox.warning(
                        self,
                        "Auto Split - Thư mục chưa được chọn",
                        "Vui lòng chọn thư mục lưu video trong 'Save Dir:' trước khi bật Auto Split.\n\n"
                        "Nhấn nút 'Select...' để chọn thư mục."
                    )
                    # Tắt auto split nếu chưa có thư mục
                    self.collection_worker.auto_split_enabled = False
                    print("❌ Auto Split disabled: No valid directory selected")
                    return

                # Enable auto split và sử dụng đường dẫn đã chọn
                self.collection_worker.auto_split_enabled = True
                self.collection_worker.auto_split_directory = auto_split_dir
                # Cập nhật config để đồng bộ
                self.config['auto_save_directory'] = auto_split_dir

                # Reset counters khi bắt đầu collection mới
                self.collection_worker.auto_split_counter = {'redwin': 0, 'bluewin': 0, 'unknown': 0}

                # Đảm bảo recognition visualization được bật để có detections
                if not self.collection_worker.enable_recognition_visualization:
                    self.collection_worker.enable_recognition_visualization = True
                    print("🔍 Auto Split: Auto-enabled recognition visualization for detection")

                print(f"✅ Auto Split enabled, directory: {self.collection_worker.auto_split_directory}")
                self.status_label.setText(f"✅ Auto Split: Đã bật - Lưu vào: {auto_split_dir}")

                # NEW: Khi Auto Split bật, KHÔNG vẽ overlay kết quả lên video
                try:
                    self.collection_worker.show_detections = False
                    if hasattr(self, 'visualization_widget') and self.visualization_widget:
                        self.visualization_widget.show_detections = False
                    print("🎯 Auto Split mode: Overlay drawing disabled")
                except Exception as e:
                    print(f"⚠️ Failed to disable overlay in Auto Split mode: {e}")
            else:
                # Disable auto split if checkbox is not checked
                if self.collection_worker:
                    self.collection_worker.auto_split_enabled = False
                    print("❌ Auto Split disabled")

            # Kết nối signals từ worker
            self.collection_worker.frame_captured.connect(self.on_frame_captured)
            self.collection_worker.stats_updated.connect(self.on_stats_updated)
            self.collection_worker.collection_completed.connect(self.on_collection_completed)
            self.collection_worker.progress_updated.connect(self.on_progress_updated)

            # Áp dụng trạng thái hiển thị nhận diện ngay khi bắt đầu (test mode không lưu video)
            try:
                viz_enabled = getattr(self, 'recognition_visualization_checkbox',
                                      None) and self.recognition_visualization_checkbox.isChecked()
                show_det = getattr(self, 'show_detection_checkbox', None) and self.show_detection_checkbox.isChecked()
                # Bật pipeline nhận diện nếu người dùng bật visualization
                if viz_enabled:
                    self.collection_worker.enable_recognition_visualization = True
                # Nếu người dùng bật bất kỳ checkbox hiển thị kết quả, bật vẽ overlay
                if viz_enabled or show_det:
                    self.collection_worker.show_detections = True
                    if hasattr(self, 'visualization_widget') and self.visualization_widget:
                        self.visualization_widget.show_detections = True
            except Exception as e:
                print(f"⚠️ Failed to apply detection visualization flags at start: {e}")

            # Kết nối timeline signal - QUAN TRỌNG: Phải connect TRƯỚC khi worker start
            # để đảm bảo nhận được signal khi video được mở
            from PySide6.QtCore import Qt
            self.collection_worker.timeline_updated.connect(
                self._on_timeline_updated,
                Qt.QueuedConnection
            )
            print("✅ Connected timeline_updated signal (QueuedConnection)")

            # Kết nối frame position signal để cập nhật timeline trong quá trình phát
            # Kết nối frame position signal với QueuedConnection để đảm bảo thread-safety
            self.collection_worker.frame_position_changed.connect(
                self._on_frame_position_changed,
                Qt.QueuedConnection
            )
            print("✅ Connected frame_position_changed signal (QueuedConnection)")

            # Kết nối video seek signal - chỉ connect đến worker's seek method (thread-safe)
            # NOTE: video_seek_requested signal được emit từ UI thread và xử lý trong worker thread
            # Sử dụng QueuedConnection để đảm bảo thread-safety
            self.collection_worker.video_seek_requested.connect(
                self.collection_worker._seek_video_frame,
                Qt.QueuedConnection
            )

            # Thiết lập timeline updates (đảm bảo timer được tạo)
            self.setup_timeline_updates()

            # Connect confidence spinbox to worker
            if hasattr(self, 'confidence_spinbox'):
                self.confidence_spinbox.spin_box.valueChanged.connect(self._on_confidence_changed)

            if collection_mode == 'web':
                self.setup_web_frame_bridge()

            # CRITICAL FIX: Set web_view cho WebCapture từ main thread sau khi worker được tạo
            if collection_mode == 'web' and web_view and self.collection_worker.web_capture:
                print("🔧 Setting web_view for thread-safe WebCapture from main thread")
                self.collection_worker.web_capture.set_web_view(web_view)

                # THÊM: Thiết lập kích thước target cho web capture
                self.collection_worker.web_capture.target_width = 800
                self.collection_worker.web_capture.target_height = 600
                print(f"🔧 Web capture target size: 800x600")

                # THREAD-SAFE FRAME CAPTURE: Kết nối WebVideoWidget với WebCapture
                if hasattr(self, 'web_video_widget'):
                    self.web_video_widget.web_capture = self.collection_worker.web_capture
                    print(
                        "🔧 Connected WebVideoWidget to WebCapture for real frame capture")  # THREAD-SAFE FRAME CAPTURE: Kết nối WebVideoWidget với WebCapture
                if hasattr(self, 'web_video_widget'):
                    self.web_video_widget.web_capture = self.collection_worker.web_capture
                    print("🔧 Connected WebVideoWidget to WebCapture for real frame capture")

                    # Bắt đầu frame capture timer với interval hợp lý
                    if use_original_fps:
                        # For original FPS, we'll use a default 30 FPS until we get the actual FPS from video
                        capture_interval = int(1000 / 30)  # Default 30 FPS
                        print("🔧 Started frame capture timer with default 30 FPS (original FPS will be detected)")
                    else:
                        capture_interval = int(1000 / min(30, self.fps_spinbox.value()))  # Max 30 FPS
                        print(f"🔧 Started frame capture timer ({capture_interval}ms interval)")
                    self.web_video_widget.frame_capture_timer.start(capture_interval)

            # QUAN TRỌNG: Sau khi connect signals, kiểm tra xem worker đã có thông tin video chưa
            # Nếu worker đã emit signal timeline_updated TRƯỚC khi connect (trong __init__),
            # thì signal bị mất. Cần emit lại hoặc gọi trực tiếp handler.
            if (hasattr(self.collection_worker, 'collection_mode') and
                    self.collection_worker.collection_mode == 'video' and
                    hasattr(self.collection_worker, '_video_total_frames') and
                    self.collection_worker._video_total_frames > 0):
                # Worker đã có thông tin video từ _setup_capture_source()
                # Nhưng signal có thể đã được emit trước khi connect
                # Kiểm tra xem UI đã nhận được chưa
                if self._video_total_frames == 0:
                    # UI chưa có thông tin, emit lại signal hoặc gọi trực tiếp handler
                    total_frames = self.collection_worker._video_total_frames
                    fps = self.collection_worker._video_fps
                    print(
                        f"🔄 [FIX] Worker has video info but UI doesn't. Re-emitting signal: {total_frames} frames, {fps:.2f} FPS")
                    # Gọi trực tiếp handler để đảm bảo cập nhật ngay
                    self._on_timeline_updated(total_frames, fps)

            self.collection_worker.start()

            # Update UI
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.save_btn.setEnabled(True)
            self.validate_btn.setEnabled(True)

            mode_display = {
                'screen': 'Screen Capture',
                'camera': 'Camera',
                'video': 'Video File',
                'web': 'Web Video'
            }.get(collection_mode, collection_mode)

            status_msg = f"Collection in progress... Mode: <span style='color: #1976D2;'>{mode_display}</span>"
            if collection_mode == 'web':
                status_msg += f"\n"

            self.status_label.setText(status_msg)

            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)

        except Exception as e:
            error_msg = f"Error starting collection: {str(e)}"
            self.status_label.setText(f"❌ {error_msg}")
            print(f"❌ Error starting collection worker: {e}")
            
            # Log traceback để debug
            import traceback
            error_trace = traceback.format_exc()
            print(f"❌ Full traceback:\n{error_trace}")
            logger.error(f"Error starting collection: {error_trace}")
            
            # Hiển thị message box để người dùng biết lỗi (chỉ khi không phải lỗi nhỏ)
            from PySide6.QtWidgets import QMessageBox
            # Chỉ hiển thị message box cho lỗi nghiêm trọng
            if "model" in str(e).lower() or "yolo" in str(e).lower() or "file" in str(e).lower():
                QMessageBox.critical(
                    self,
                    "Lỗi khởi động",
                    f"Không thể khởi động recorder:\n\n{str(e)}\n\n"
                    f"Vui lòng kiểm tra:\n"
                    f"- File best.pt có tồn tại không\n"
                    f"- Đường dẫn đến model có đúng không\n"
                    f"- Các thư viện cần thiết đã được cài đặt chưa"
                )
            else:
                QMessageBox.warning(
                    self,
                    "Lỗi khởi động",
                    f"Không thể khởi động recorder:\n\n{str(e)}\n\n"
                    f"Vui lòng thử lại hoặc kiểm tra cài đặt."
                )
            
            # Vẫn enable start button để người dùng có thể thử lại
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            
            # Cleanup nếu worker đã được tạo một phần
            if hasattr(self, 'collection_worker') and self.collection_worker:
                try:
                    self.collection_worker.stop()
                    self.collection_worker = None
                except:
                    pass

    def test_web_url(self, url):
        """Kiểm tra xem URL web video có thể truy cập được không"""
        try:
            # Simple URL validation
            parsed = urlparse(url)
            if not parsed.scheme or not parsed.netloc:
                return False, "Invalid URL format"

            # Try to make a HEAD request to check if URL is accessible
            response = requests.head(url, timeout=5, allow_redirects=True)
            if response.status_code == 200:
                return True, "URL is accessible"
            else:
                return False, f"URL returned status code: {response.status_code}"

        except Exception as e:
            return False, f"URL test failed: {str(e)}"

    def stop_collection(self):
        """Dừng thu thập dữ liệu"""
        # THREAD-SAFE FRAME CAPTURE: Dừng frame capture timer
        if hasattr(self, 'web_video_widget') and self.web_video_widget.frame_capture_timer.isActive():
            self.web_video_widget.frame_capture_timer.stop()
            print("🔧 Stopped frame capture timer")

            # Dừng cập nhật timeline
            self.stop_timeline_updates()

            # Clear shared frame buffer
            if self.collection_worker and hasattr(self.collection_worker, 'web_capture'):
                self.collection_worker.web_capture.clear_frame_buffer()

        if self.collection_worker:
            self.collection_worker.stop()
            self.collection_worker.wait()

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.validate_btn.setEnabled(False)
        self.status_label.setText("Collection stopped")

        self.progress_bar.setVisible(False)

    def save_dataset(self):
        """Lưu dataset"""
        if not self.collection_worker:
            return

        directory = QFileDialog.getExistingDirectory(self, "Select Dataset Directory")
        if directory:
            self.status_label.setText("Saving dataset...")
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)

            # Save in separate thread to avoid blocking UI
            def save_worker():
                try:
                    self.collection_worker.save_dataset(directory)
                except Exception as e:
                    print(f"Save error: {e}")

            save_thread = threading.Thread(target=save_worker)
            save_thread.start()

    def validate_training_quality(self):
        """Kiểm tra chất lượng dataset cho training - BÁO CÁO CHI TIẾT"""
        if not self.collection_worker:
            self.status_label.setText("❌ Không có collection worker đang chạy")
            return

        try:
            # Lấy thông tin từ collection worker
            total_frames = len(self.collection_worker.frame_buffer)
            categories = set()
            frame_intervals = []

            # Phân tích frame buffer
            for frame_data in self.collection_worker.frame_buffer:
                if 'category' in frame_data:
                    categories.add(frame_data['category'])
                if 'timestamp' in frame_data:
                    frame_intervals.append(frame_data['timestamp'])

            # Tính toán độ đa dạng frame
            frame_diversity = len(categories)

            # Tính toán FPS thực tế
            effective_fps = 0
            if len(frame_intervals) > 1:
                # Sắp xếp thời gian
                frame_intervals.sort()
                total_time = frame_intervals[-1] - frame_intervals[0]
                if total_time > 0:
                    effective_fps = (len(frame_intervals) - 1) / total_time

            # Tính toán thời gian thu thập ước tính
            estimated_collection_time = 0
            if effective_fps > 0:
                estimated_collection_time = total_frames / effective_fps

            # Đánh giá chất lượng
            quality_assessment = ""
            recommendations = []

            if total_frames < 100:
                quality_assessment = "❌ KÉM"
                recommendations.append("Tăng thời gian thu thập hoặc giảm khoảng cách lưu frame")
            elif total_frames < 300:
                quality_assessment = "⚠️ TRUNG BÌNH"
                recommendations.append("Có thể cần thêm dữ liệu cho training tốt hơn")
            elif total_frames < 500:
                quality_assessment = "✅ TỐT"
                recommendations.append("Đủ dữ liệu cho training cơ bản")
            else:
                quality_assessment = "🌟 XUẤT SẮC"
                recommendations.append("Dữ liệu rất đầy đủ cho training chất lượng cao")

            if frame_diversity < 2:
                recommendations.append("Thêm nhiều category khác nhau để cải thiện độ đa dạng")

            if effective_fps < 2:
                recommendations.append("FPS quá thấp - kiểm tra cài đặt thu thập")
            elif effective_fps > 15:
                recommendations.append("FPS cao - có thể giảm để tiết kiệm tài nguyên")

            # Tạo báo cáo chi tiết
            report = f"""📊 BÁO CÁO CHẤT LƯỢNG DATASET CHO TRAINING
        {'=' * 50}

📈 THỐNG KÊ TỔNG QUAN:
   • Tổng số frame: {total_frames:,}
   • Số category: {frame_diversity}
   • Categories: {', '.join(sorted(categories)) if categories else 'Không có'}
   • FPS thực tế: {effective_fps:.2f}
   • Thời gian thu thập ước tính: {estimated_collection_time:.1f} giây

🏆 ĐÁNH GIÁ CHẤT LƯỢNG:
   • {quality_assessment}

💡 KHUYẾN NGHỊ:
"""
            for i, rec in enumerate(recommendations, 1):
                report += f"   {i}. {rec}\n"

            if not recommendations:
                report += "   • Không có khuyến nghị - dataset đạt chuẩn!\n"

            report += f"""
⚙️ CÀI ĐẶT HIỆN TẠI:
   • Khoảng cách lưu frame: {self.save_interval_spinbox.value()} giây
   • FPS thu thập: {self.fps_spinbox.value()}
   • Kích thước buffer: {self.buffer_spinbox.value()}
   • Chế độ thu thập: {self.collection_worker.collection_mode if self.collection_worker else 'Không xác định'}

📋 TIÊU CHÍ ĐÁNH GIÁ:
   • < 100 frame: Kém
   • 100-300 frame: Trung bình  
   • 300-500 frame: Tốt
   • > 500 frame: Xuất sắc
"""

            # Hiển thị báo cáo
            from PySide6.QtWidgets import QTextEdit, QVBoxLayout, QDialog, QPushButton, QLabel

            dialog = QDialog(self)
            dialog.setWindowTitle("📊 Báo Cáo Chất Lượng Dataset")
            dialog.setMinimumSize(600, 500)
            dialog.setStyleSheet("""
                QDialog {
                    background-color: #1e1e1e;
                    color: #e0e0e0;
                }
                QTextEdit {
                    background-color: #2a2a2a;
                    color: #e0e0e0;
                    border: 1px solid #444444;
                    border-radius: 8px;
                    padding: 10px;
                    font-family: 'Courier New', monospace;
                    font-size: 10px;
                }
                QPushButton {
                    background-color: #2196F3;
                    color: white;
                    border: none;
                    border-radius: 4px;
                    padding: 8px 16px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #1976D2;
                }
            """)

            layout = QVBoxLayout(dialog)

            title = QLabel("📊 Báo Cáo Chất Lượng Dataset Cho Training")
            title.setStyleSheet("font-size: 14px; font-weight: bold; color: #00bcd4; padding: 10px;")
            layout.addWidget(title)

            text_edit = QTextEdit()
            text_edit.setPlainText(report)
            text_edit.setReadOnly(True)
            layout.addWidget(text_edit)

            close_btn = QPushButton("Đóng")
            close_btn.clicked.connect(dialog.close)
            layout.addWidget(close_btn)

            dialog.exec()

            # Cập nhật status bar
            self.status_label.setText(f"📊 Đã kiểm tra chất lượng: {total_frames} frames, {quality_assessment}")

        except Exception as e:
            self.status_label.setText(f"❌ Lỗi kiểm tra chất lượng: {str(e)}")
            print(f"Error in validate_training_quality: {e}")

    def process_and_classify_video(self):
        """
        Xử lý video với YOLOv8 - Nâng cấp lên async processing
        Giữ lại cho backward compatibility nhưng chuyển sang dùng async processor
        """
        video_path, _ = QFileDialog.getOpenFileName(self, "Select Video to Process", "",
                                                    "Video Files (*.mp4 *.avi *.mov)")
        if not video_path:
            return

        # Sử dụng async processor thay vì xử lý đồng bộ
        self.start_smart_video_splitting(video_path)

    def save_match(self, frames, decision, fps, width, height, output_dir):
        if not frames:
            return

        match_result = "unknown"
        if decision["bluewin"]:
            match_result = "bluewin"
        elif decision["redwin"]:
            match_result = "redwin"

        output_path = os.path.join(output_dir, match_result)
        os.makedirs(output_path, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_filename = os.path.join(output_path, f"match_{timestamp}.mp4")

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_filename, fourcc, fps, (width, height))

        for frame in frames:
            out.write(frame)
        out.release()

    def on_frame_captured(self, frame, category, detections=None):
        """Xử lý frame được thu thập với detection results - ENHANCED"""
        # Sử dụng local counter thay vì global counter từ worker
        if not hasattr(self, '_display_frame_counter'):
            self._display_frame_counter = 0
        self._display_frame_counter += 1

        # Log detection results thời gian thực
        if detections and len(detections) > 0:
            current_time = datetime.now().strftime('%H:%M:%S.%f')[:-3]
            print(f"🎯 [{current_time}] FRAME #{self._display_frame_counter}: {len(detections)} detections")
            for det in detections:
                name = det.get('name', 'unknown')
                confidence = det.get('confidence', 0.0)
                bbox = det.get('bbox', [0, 0, 0, 0])
                print(f"   📋 {name}: {confidence:.2f} confidence at ({bbox[0]:.0f},{bbox[1]:.0f})")

        # Chỉ truyền local counter để tránh số tăng quá nhanh
        self.visualization_widget.update_frame(frame, category, self._display_frame_counter, detections)

    def on_stats_updated(self, stats):
        """Cập nhật thống kê - MỞ RỘNG HỖ TRỢ WEB"""
        collection_mode = stats.get('collection_mode', 'unknown')
        mode_info = ""
        if collection_mode == 'web':
            mode_info = " (Web Video)"
        elif collection_mode == 'screen':
            mode_info = " (Screen Capture)"
        elif collection_mode == 'camera':
            mode_info = " (Camera)"
        elif collection_mode == 'video':
            mode_info = " (Video File)"

        # Get auto-save info
        auto_save_enabled = self.config.get('auto_save_enabled', False)
        auto_save_dir = self.config.get('auto_save_directory', '')
        auto_save_status = "ĐANG BẬT" if auto_save_enabled else "ĐANG TẮT"

        # Get current processing settings
        color_conv = self.config.get('color_conversion', 'BGR to Gray')
        use_custom_canny = self.config.get('use_custom_canny', False)
        canny_low = self.config.get('canny_low_threshold', 119)
        canny_high = self.config.get('canny_high_threshold', 250)
        use_morph = self.config.get('use_morphological_ops', False)
        use_bc = self.config.get('use_brightness_contrast', False)
        use_blur = self.config.get('use_gaussian_blur', False)

        # Get video export settings
        export_type = self.config.get('export_type', 'image')
        keep_original_speed = self.config.get('keep_original_speed', True)
        original_video_fps = self.config.get('original_video_fps', 0)
        video_fps_setting = self.config.get('video_fps', 30)

        video_info = ""
        if export_type == 'video':
            if keep_original_speed and original_video_fps > 0:
                video_info = f"""
        --- Video Export ---
        Export Type: Video (MP4)
        Keep Original Speed: Enabled (Default)
        Original Video FPS: {original_video_fps:.2f}
        """
            else:
                video_info = f"""
        --- Video Export ---
        Export Type: Video (MP4)
        Keep Original Speed: Disabled
        Video FPS Setting: {video_fps_setting}
        """

        stats_text = f"""Collection Statistics{mode_info}:
        {'=' * 40}
        Total Frames: {stats.get('total_frames', 0)}
        FPS: {stats.get('fps', 0)}
        Current Category: {stats.get('current_category', 'unknown')}
        Collection Mode: {stats.get('collection_mode', 'unknown')}

        --- Frame Saving ---
        Save Interval: {self.config.get('frame_save_interval', 1.0)} giây {'(ĐANG BẬT)' if self.config.get('frame_save_enabled', True) else '(ĐANG TẮT)'}
        Auto-save: {auto_save_status}
        Auto-save Folder: {os.path.basename(auto_save_dir) if auto_save_dir else 'N/A'}
{video_info}
        --- Image Processing ---
        Color Conversion: {self.config.get('color_conversion', 'BGR to Gray')}
        Custom Canny: {'Enabled' if self.config.get('use_custom_canny', False) else 'Disabled'}
        Canny Threshold: {self.config.get('canny_low_threshold', 119)}-{self.config.get('canny_high_threshold', 250) if self.config.get('use_custom_canny', False) else 'N/A'}
        Morphological Ops: {'Enabled' if self.config.get('use_morphological_ops', False) else 'Disabled'}
        Brightness/Contrast: {'Enabled' if self.config.get('use_brightness_contrast', False) else 'Disabled'}
        Gaussian Blur: {'Enabled' if self.config.get('use_gaussian_blur', False) else 'Disabled'}


        --- System Info ---
        Buffer Size: {stats.get('buffer_size', 0)}
        Memory Usage: {stats.get('memory_usage_mb', 0)} MB
        Elapsed Time: {stats.get('elapsed_time', 0):.2f}s
"""
        self.stats_text.setPlainText(stats_text)

    def on_collection_completed(self):
        """Xử lý khi hoàn thành collection"""

        self.stop_timeline_updates()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("Collection completed")
        self.progress_bar.setVisible(False)

    def on_progress_updated(self, progress, message):
        """Cập nhật tiến trình"""
        self.progress_bar.setValue(progress)
        self.status_label.setText(message)

    def _show_video_timeline(self, show=True):
        """Hiển thị/ẩn video timeline"""
        # Show/hide the entire timeline panel
        if hasattr(self, 'timeline_panel'):
            self.timeline_panel.setVisible(show)

        self.video_timeline_slider.setVisible(show)
        self.timeline_info_label.setVisible(show)

        if show:
            self.status_label.setText("Video timeline: Kéo slider để di chuyển frame")
        else:
            self.status_label.setText("Ready")

    def _update_video_timeline_info(self, total_frames, fps):
        """Cập nhật thông tin video cho timeline"""
        self._video_total_frames = total_frames
        self._video_fps = fps
        self.video_timeline_slider.setValue(0)
        self.timeline_info_label.setText(f"Frame: 1/{total_frames} | Time: 00:00")
        print(f"🎬 Video timeline updated: {total_frames} frames, {fps} FPS")

    def _on_mode_changed(self):
        """Xử lý thay đổi collection mode - MỞ RỘNG HỖ TRỢ WEB"""
        sender = self.sender()

        if sender == self.video_radio and self.video_radio.isChecked():
            # Show video file selection panel
            if hasattr(self, 'video_panel'):
                self.video_panel.setVisible(True)
            if hasattr(self, 'web_panel'):
                self.web_panel.setVisible(False)  # Hide web panel
            # Show video timeline
            self._show_video_timeline(True)
            self._validate_video_selection()
        elif sender == self.web_radio and self.web_radio.isChecked():  # NEW
            # Show web video selection panel
            if hasattr(self, 'web_panel'):
                self.web_panel.setVisible(True)
            if hasattr(self, 'video_panel'):
                self.video_panel.setVisible(False)  # Hide video panel
            # Hide video timeline for web mode
            self._show_video_timeline(False)
            self.status_label.setText("Web video mode selected - Video will be loaded from web")
        else:
            # Hide both panels for other modes
            if hasattr(self, 'video_panel'):
                self.video_panel.setVisible(False)
            if hasattr(self, 'web_panel'):
                self.web_panel.setVisible(False)
            # Hide video timeline for other modes (screen, camera)
            self._show_video_timeline(False)

        # Ensure only one mode is selected at a time
        if sender == self.screen_radio and self.screen_radio.isChecked():
            self.camera_radio.setChecked(False)
            self.video_radio.setChecked(False)
            self.web_radio.setChecked(False)  # NEW
        elif sender == self.camera_radio and self.camera_radio.isChecked():
            self.screen_radio.setChecked(False)
            self.video_radio.setChecked(False)
            self.web_radio.setChecked(False)  # NEW
        elif sender == self.video_radio and self.video_radio.isChecked():
            self.screen_radio.setChecked(False)
            self.camera_radio.setChecked(False)
            self.web_radio.setChecked(False)  # NEW
        elif sender == self.web_radio and self.web_radio.isChecked():  # NEW
            self.screen_radio.setChecked(False)
            self.camera_radio.setChecked(False)
            self.video_radio.setChecked(False)

    def _on_data_collection_method_changed(self):
        """Xử lý thay đổi data collection method - NEW"""
        sender = self.sender()

        # Safely get widget values with fallback
        width = getattr(self, '_width_spinbox', self.__dict__.get('width_spinbox')).value() if hasattr(self,
                                                                                                       'width_spinbox') else 800
        height = getattr(self, '_height_spinbox', self.__dict__.get('height_spinbox')).value() if hasattr(self,
                                                                                                          'height_spinbox') else 533
        aspect_ratio = getattr(self, '_aspect_ratio_combo',
                               self.__dict__.get('aspect_ratio_combo')).currentText() if hasattr(self,
                                                                                                 'aspect_ratio_combo') else '3:2'

        if sender == self.data_opencv_radio and self.data_opencv_radio.isChecked():
            # OpenCV mode selected
            self.config['data_collection_method'] = 'opencv'

            # Update dimensions based on current aspect ratio settings
            self.config['target_width'] = width
            self.config['target_height'] = height
            self.config['aspect_ratio'] = aspect_ratio
            # Set target_image_size for backward compatibility
            self.config['target_image_size'] = height

        elif sender == self.data_yolo8_radio and self.data_yolo8_radio.isChecked():
            # Yolo8 mode selected
            self.config['data_collection_method'] = 'yolo8'

            # Update dimensions based on current aspect ratio settings
            self.config['target_width'] = width
            self.config['target_height'] = height
            self.config['aspect_ratio'] = aspect_ratio
            # Set target_image_size for backward compatibility (use width for square images)
            self.config['target_image_size'] = width

        # Debug output
        print(f"✅ Method changed to: {self.config['data_collection_method']}")

    def _update_color_conversion(self, text):
        """Cập nhật color conversion real-time"""
        self.config['color_conversion'] = text
        if hasattr(self, 'collection_worker') and self.collection_worker and self.collection_worker.isRunning():
            print(f"🔄 Color conversion updated: {text}")

    def _update_canny_enabled(self, enabled):
        """Cập nhật Canny enabled real-time"""
        self.config['use_custom_canny'] = enabled
        if hasattr(self, 'collection_worker') and self.collection_worker and self.collection_worker.isRunning():
            print(f"🔄 Canny enabled updated: {enabled}")

    def _update_canny_low(self, value):
        """Cập nhật Canny low threshold real-time"""
        self.config['canny_low_threshold'] = value
        if hasattr(self, 'collection_worker') and self.collection_worker and self.collection_worker.isRunning():
            print(f"🔄 Canny low threshold updated: {value}")

    def _update_canny_high(self, value):
        """Cập nhật Canny high threshold real-time"""
        self.config['canny_high_threshold'] = value
        if hasattr(self, 'collection_worker') and self.collection_worker and self.collection_worker.isRunning():
            print(f"🔄 Canny high threshold updated: {value}")

    def _update_preprocessing_enabled(self, enabled):
        """Cập nhật preprocessing enabled real-time"""
        self.config['preprocessing_enabled'] = enabled
        if hasattr(self, 'collection_worker') and self.collection_worker and self.collection_worker.isRunning():
            self.collection_worker.preprocessing_enabled = enabled
            print(f"🔄 Preprocessing enabled updated: {enabled}")

    def _update_hsv_enabled(self, enabled):
        """Cập nhật HSV thresholding enabled real-time"""
        self.config['use_hsv_thresholding'] = enabled
        if hasattr(self, 'collection_worker') and self.collection_worker and self.collection_worker.isRunning():
            print(f"🔄 HSV thresholding updated: {enabled}")

    def _update_canny_edge_enabled(self, enabled):
        """Cập nhật Canny edge detection enabled real-time"""
        self.config['use_canny_edge'] = enabled
        if hasattr(self, 'collection_worker') and self.collection_worker and self.collection_worker.isRunning():
            print(f"🔄 Canny edge detection updated: {enabled}")

    def _update_hsv_lower_h(self, value):
        """Cập nhật HSV lower H real-time"""
        self.config['hsv_lower_h'] = value
        if hasattr(self, 'collection_worker') and self.collection_worker and self.collection_worker.isRunning():
            print(f"🔄 HSV lower H updated: {value}")

    def _update_hsv_lower_s(self, value):
        """Cập nhật HSV lower S real-time"""
        self.config['hsv_lower_s'] = value
        if hasattr(self, 'collection_worker') and self.collection_worker and self.collection_worker.isRunning():
            print(f"🔄 HSV lower S updated: {value}")

    def _update_hsv_lower_v(self, value):
        """Cập nhật HSV lower V real-time"""
        self.config['hsv_lower_v'] = value
        if hasattr(self, 'collection_worker') and self.collection_worker and self.collection_worker.isRunning():
            print(f"🔄 HSV lower V updated: {value}")

    def _on_export_type_changed(self, checked):
        """Xử lý khi thay đổi loại xuất (Image/Video) - Grid Layout Version"""
        if not checked:
            return

        # Xác định loại xuất được chọn
        is_image = self.export_image_radio.isChecked()
        is_video = self.export_video_radio.isChecked()

        # Sử dụng export_layout đã lưu để ẩn/hiện controls
        if not hasattr(self, 'export_layout'):
            return

        # Image Format - Row 1
        if hasattr(self, 'image_format_combo') and hasattr(self, 'image_format_label'):
            self.image_format_combo.setVisible(is_image)
            self.image_format_label.setVisible(is_image)

        # Video Format - Row 2
        if hasattr(self, 'video_format_combo') and hasattr(self, 'video_format_label'):
            self.video_format_combo.setVisible(is_video)
            self.video_format_label.setVisible(is_video)

        # Video Codec - Row 3
        if hasattr(self, 'video_codec_combo') and hasattr(self, 'codec_label'):
            self.video_codec_combo.setVisible(is_video)
            self.codec_label.setVisible(is_video)

        # Video FPS - Row 4
        if hasattr(self, 'video_fps_spinbox') and hasattr(self, 'video_fps_label'):
            self.video_fps_spinbox.setVisible(is_video)
            self.video_fps_label.setVisible(is_video)

        # Keep Original Speed - Row 5
        if hasattr(self, 'keep_original_speed_checkbox') and hasattr(self, 'keep_original_speed_label'):
            self.keep_original_speed_checkbox.setVisible(is_video)
            self.keep_original_speed_label.setVisible(is_video)
            if is_video:
                self.keep_original_speed_checkbox.setChecked(True)

        # CRF - Row 6
        if hasattr(self, 'crf_widget') and hasattr(self, 'crf_label'):
            self.crf_widget.setVisible(is_video)
            self.crf_label.setVisible(is_video)

        # Preset - Row 6
        if hasattr(self, 'video_preset_combo') and hasattr(self, 'preset_label'):
            self.video_preset_combo.setVisible(is_video)
            self.preset_label.setVisible(is_video)

        # Video Resolution - Row 7
        if hasattr(self, 'video_resolution_combo') and hasattr(self, 'resolution_label'):
            self.video_resolution_combo.setVisible(is_video)
            self.resolution_label.setVisible(is_video)

        # Custom Resolution - Row 8
        if hasattr(self, 'custom_res_widget') and hasattr(self, 'custom_res_label'):
            if is_video and hasattr(self, 'video_resolution_combo'):
                is_custom = self.video_resolution_combo.combo_box.currentText() == "Custom"
                self.custom_res_widget.setVisible(is_custom)
                self.custom_res_label.setVisible(is_custom)
            else:
                self.custom_res_widget.setVisible(False)
                self.custom_res_label.setVisible(False)

        # Cập nhật config
        self.config['export_type'] = 'image' if is_image else 'video'
        print(f"🔄 Export type changed to: {self.config['export_type']}")

    def _update_custom_resolution_visibility(self, text):
        """Cập nhật visibility của custom resolution widget"""
        if hasattr(self, 'custom_res_widget') and hasattr(self, 'custom_res_label') and hasattr(self,
                                                                                                'export_video_radio'):
            is_video = self.export_video_radio.isChecked()
            is_custom = text == "Custom"
            self.custom_res_widget.setVisible(is_video and is_custom)
            self.custom_res_label.setVisible(is_video and is_custom)

    def _update_aspect_ratio(self):
        """Cập nhật chiều cao dựa trên tỷ lệ khung hình - IMPROVED WITH 16:9"""
        # Safely get widgets with fallbacks
        width_spinbox = getattr(self, '_width_spinbox', self.__dict__.get('width_spinbox'))
        height_spinbox = getattr(self, '_height_spinbox', self.__dict__.get('height_spinbox'))
        aspect_combo = getattr(self, '_aspect_ratio_combo', self.__dict__.get('aspect_ratio_combo'))

        if not all([width_spinbox, height_spinbox, aspect_combo]):
            return  # Exit if widgets not available

        current_width = width_spinbox.value()
        aspect_ratio_text = aspect_combo.currentText()

        # Parse aspect ratio - THÊM 16:9
        if aspect_ratio_text == "1:1":
            height = current_width
        elif aspect_ratio_text == "3:2":
            height = int(current_width * 2 / 3)
        elif aspect_ratio_text == "4:3":
            height = int(current_width * 3 / 4)
        elif aspect_ratio_text == "16:9":  # THÊM
            height = int(current_width * 9 / 16)
        elif aspect_ratio_text == "3:4":
            height = int(current_width * 4 / 3)
        else:
            height = int(current_width * 9 / 16)  # Default to 16:9

        # Ensure minimum dimensions
        height = max(64, height)
        width = max(64, current_width)

        # Update height spinbox (read-only)
        height_spinbox.blockSignals(True)  # Block signals to avoid recursion
        height_spinbox.setValue(height)
        height_spinbox.blockSignals(False)

        # Update config
        self.config['target_width'] = width
        self.config['target_height'] = height
        self.config['aspect_ratio'] = aspect_ratio_text

        # Update target_image_size based on current method
        if hasattr(self, 'data_opencv_radio') and self.data_opencv_radio.isChecked():
            self.config['target_image_size'] = height  # OpenCV uses height
        elif hasattr(self, 'data_yolo8_radio') and self.data_yolo8_radio.isChecked():
            self.config['target_image_size'] = width  # Yolo8 uses width

        # Show current dimensions
        tool_tip = f"Kích thước ảnh xuất ra: {width}x{height} ({aspect_ratio_text})"
        height_spinbox.setToolTip(tool_tip)
        width_spinbox.setToolTip(f"Chiều rộng tính theo pixel cho ảnh xuất ra\n{tool_tip}")

    def _browse_video_file(self):
        """Mở dialog chọn file video"""
        from PySide6.QtWidgets import QFileDialog

        video_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.m4v);;All Files (*)"
        )

        if video_path:
            # Update label with selected file
            filename = os.path.basename(video_path)
            self.video_file_label.setText(f"Selected: {filename}")
            self.video_file_label.setStyleSheet("""
                QLabel {
                    background-color: #1e3a5f;
                    border: 1px solid #00bcd4;
                    border-radius: 4px;
                    padding: 5px;
                    color: #00bcd4;
                }
            """)

            # Store the path in config for later use
            self.config['video_path'] = video_path
            self.status_label.setText(f"Video selected: {filename}")

    def _validate_video_selection(self):
        """Kiểm tra xem video đã được chọn chưa"""
        video_path = self.config.get('video_path', '')

        if video_path and os.path.exists(video_path):
            filename = os.path.basename(video_path)
            self.video_file_label.setText(f"Selected: {filename}")
            self.video_file_label.setStyleSheet("""
                QLabel {
                    background-color: #1e3a5f;
                    border: 1px solid #00bcd4;
                    border-radius: 4px;
                    padding: 5px;
                    color: #00bcd4;
                }
            """)
        else:
            self.video_file_label.setText("Please select a video file")
            self.video_file_label.setStyleSheet("""
                QLabel {
                    background-color: #3a1e1e;
                    border: 1px solid #f44336;
                    border-radius: 4px;
                    padding: 5px;
                    color: #f44336;
                }
            """)

    def closeEvent(self, event):
        """Xử lý khi đóng ứng dụng"""
        if self.collection_worker and self.collection_worker.isRunning():
            self.collection_worker.stop()
            self.collection_worker.wait()
        # Đảm bảo giải phóng WebEngine trước khi thoát để tránh lỗi GL context
        try:
            import logging
            logging.info("Đang đóng WebEngineView và giải phóng tài nguyên...")
        except Exception:
            pass
        try:
            from PySide6.QtWebEngineWidgets import QWebEngineView
            from PySide6.QtWebEngineCore import QWebEngineProfile
            if hasattr(self, 'web_view') and isinstance(self.web_view, QWebEngineView):
                try:
                    # Xóa nội dung để giải phóng texture/resources
                    self.web_view.setHtml("")
                except Exception:
                    pass
                try:
                    self.web_view.close()
                    self.web_view.deleteLater()
                except Exception:
                    pass
            # Giảm tài nguyên profile mặc định
            try:
                profile = QWebEngineProfile.defaultProfile()
                profile.setHttpCacheType(QWebEngineProfile.MemoryHttpCache)
            except Exception:
                pass
        except Exception:
            pass
        event.accept()

    def show_message(self, title, message, icon=QMessageBox.Information):
        """Hiển thị message box với icon ứng dụng"""
        msg = QMessageBox(self)
        msg.setWindowIcon(self.get_icon("logo.png"))  # Sẽ tự động tìm trong resources/icons/
        msg.setIcon(icon)
        msg.setWindowTitle(title)
        msg.setText(message)
        msg.exec()


def main():
    """Hàm chính"""
    # Thiết lập logging để ghi ra file log.txt ngay khi khởi động
    try:
        import logging, os, sys
        from datetime import datetime

        base_dir = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
        log_path = os.path.join(base_dir, "log.txt")

        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(log_path, mode="a", encoding="utf-8"),
            ],
        )

        logging.info("=== Ứng dụng bắt đầu ===")
        logging.info(f"Executable: {sys.executable}")
        logging.info(f"Args: {sys.argv}")
        logging.info(f"Log file: {log_path}")

        def _log_excepthook(exctype, value, tb):
            logging.exception("Unhandled exception", exc_info=(exctype, value, tb))
        sys.excepthook = _log_excepthook
    except Exception:
        # Nếu logging gặp lỗi, tiếp tục chạy app để không chặn khởi động
        pass

    try:
        # Ưu tiên Desktop OpenGL và chia sẻ context để QWebEngine render ổn định
        try:
            from PySide6.QtCore import Qt, QCoreApplication
            QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
            QCoreApplication.setAttribute(Qt.AA_UseDesktopOpenGL)
        except Exception:
            pass

        app = QApplication(sys.argv)

        # Khởi tạo QtWebEngine ngay sau khi tạo QApplication
        try:
            from PySide6.QtWebEngineCore import QtWebEngine
            QtWebEngine.initialize()
        except Exception:
            pass

        # Đặt biểu tượng ứng dụng ở mức Application để hiện trên taskbar Windows
        try:
            app_icon_path = Functions.set_svg_icon("logo.ico") or Functions.set_svg_icon("logo.png")
            if app_icon_path:
                app.setWindowIcon(QIcon(app_icon_path))
        except Exception:
            pass

        # Thiết lập font
        font = QFont("Arial", 10)
        app.setFont(font)

        # Tạo và hiển thị ứng dụng
        window = EnhancedOpenCVDataCollector()
        window.show()

        ret = app.exec()
        try:
            import logging
            logging.info(f"Ứng dụng thoát với mã: {ret}")
        except Exception:
            pass
        sys.exit(ret)
    except Exception as e:
        # Ghi log lỗi khởi động
        try:
            import logging
            logging.exception("Lỗi khởi động ứng dụng", exc_info=True)
        except Exception:
            pass
        # Thử hiển thị thông báo lỗi ngắn gọn (nếu có thể)
        try:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(None, "Startup Error", str(e))
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()