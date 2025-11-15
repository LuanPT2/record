"""
Sử dụng QWebEngineView thay vì external Chrome process
"""

from qt_core import *
import sys


class WebPanel(QWidget):
    """Panel chứa web browser được nhúng hoàn toàn"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()
        self.configure_web_settings()
    
    def setup_ui(self):
        """Thiết lập giao diện"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Control bar
        control_bar = QWidget()
        control_layout = QHBoxLayout(control_bar)
        control_layout.setContentsMargins(5, 5, 5, 5)
        
        # Back button
        self.back_btn = QPushButton("← Back")
        self.back_btn.setFixedWidth(80)
        self.back_btn.clicked.connect(self.go_back)
        control_layout.addWidget(self.back_btn)
        
        # Forward button
        self.forward_btn = QPushButton("Forward →")
        self.forward_btn.setFixedWidth(100)
        self.forward_btn.clicked.connect(self.go_forward)
        control_layout.addWidget(self.forward_btn)
        
        # Refresh button
        self.refresh_btn = QPushButton("🔄 Refresh")
        self.refresh_btn.setFixedWidth(100)
        self.refresh_btn.clicked.connect(self.refresh)
        control_layout.addWidget(self.refresh_btn)
        
        # URL bar
        self.url_bar = QLineEdit()
        self.url_bar.setPlaceholderText("Enter URL...")
        self.url_bar.returnPressed.connect(self.navigate_to_url)
        control_layout.addWidget(self.url_bar, 1)  # Stretch factor 1
        
        # Go button
        self.go_btn = QPushButton("Go")
        self.go_btn.setFixedWidth(60)
        self.go_btn.clicked.connect(self.navigate_to_url)
        control_layout.addWidget(self.go_btn)
        
        layout.addWidget(control_bar)
        
        # Web view - QUAN TRỌNG: Đây là phần chứa nội dung web
        self.web_view = QWebEngineView()
        
        # Connect signals để cập nhật URL bar
        self.web_view.urlChanged.connect(self.update_url_bar)
        self.web_view.loadStarted.connect(self.on_load_started)
        self.web_view.loadFinished.connect(self.on_load_finished)
        
        layout.addWidget(self.web_view, 1)  # Stretch factor 1 - chiếm toàn bộ không gian
        
        # Style
        self.setStyleSheet("""
            QWidget {
                background-color: #2b2b2b;
            }
            QPushButton {
                background-color: #3c3c3c;
                color: white;
                border: 1px solid #555;
                border-radius: 4px;
                padding: 5px;
            }
            QPushButton:hover {
                background-color: #4a4a4a;
            }
            QPushButton:pressed {
                background-color: #2a2a2a;
            }
            QLineEdit {
                background-color: #3c3c3c;
                color: white;
                border: 1px solid #555;
                border-radius: 4px;
                padding: 5px;
            }
        """)
    
    def configure_web_settings(self):
        """Cấu hình settings cho web engine"""
        settings = self.web_view.settings()
        
        # Enable các tính năng cần thiết
        settings.setAttribute(QWebEngineSettings.PluginsEnabled, True)
        settings.setAttribute(QWebEngineSettings.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.AutoLoadImages, True)
        settings.setAttribute(QWebEngineSettings.AllowRunningInsecureContent, True)
        settings.setAttribute(QWebEngineSettings.LocalStorageEnabled, True)
        settings.setAttribute(QWebEngineSettings.LocalContentCanAccessRemoteUrls, True)
        settings.setAttribute(QWebEngineSettings.PlaybackRequiresUserGesture, False)  # Auto-play video
        
        # Profile settings
        profile = self.web_view.page().profile()
        profile.setHttpUserAgent(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    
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


# Demo application
class MainWindow(QWidget):
    """Cửa sổ chính để demo"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Newline Browser")
        self.setGeometry(100, 100, 1200, 800)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Tạo web panel
        self.web_panel = WebPanel()
        layout.addWidget(self.web_panel)
        
        # Load trang mặc định
        self.web_panel.load_url("https://www.youtube.com")


def main():
    """Hàm chính"""
    app = QApplication(sys.argv)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
