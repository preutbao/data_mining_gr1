# 📈 Dự báo Giá Tài sản Tài chính bằng Ensemble Machine Learning & Chỉ số Proxy Tâm lý (Bối cảnh Việt Nam)

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Latest-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📖 Giới thiệu Tổng quan
Kho lưu trữ (Repository) này chứa toàn bộ mã nguồn của đường ống dữ liệu (Data Pipeline) và Trích xuất Đặc trưng (Feature Engineering) phục vụ cho bài toán dự báo giá tài sản tài chính (Crypto/Chứng khoán) bằng các mô hình Học máy Kết hợp (Ensemble Machine Learning).

[cite_start]Đóng góp lớn nhất của dự án này là việc **bản địa hóa Chỉ số Bất ổn Chính sách Kinh tế (EPU)**[cite: 1]. Thay vì phụ thuộc vào các nguồn dữ liệu trả phí của nước ngoài như RavenPack, dự án tự xây dựng **Chỉ số Bất ổn dựa trên Tìm kiếm tại Việt Nam (VSUI)** thông qua API của Google Trends. [cite_start]Phương pháp phân loại và chọn lọc từ khóa được tuân thủ nghiêm ngặt theo khung lý thuyết của Baker, Bloom và Davis[cite: 3].

## 🗂️ Cấu trúc Dự án

Dự án được chia thành 2 kịch bản (scripts) chạy độc lập để đảm bảo tính module và ngăn ngừa việc sập hệ thống do lỗi mạng API:

* `1_data_collection.py`: Tự động hóa việc thu thập và hợp nhất (merge) dữ liệu từ 3 nguồn:
    * **Yahoo Finance API:** Giá lịch sử của các Tài sản Mục tiêu (BTC, AAVE, LINK...) và các chỉ báo Vĩ mô (Vàng, Dầu thô).
    * [cite_start]**PolicyUncertainty.com:** Chỉ số EPU hàng ngày của Mỹ[cite: 1].
    * **Google Trends API:** Điểm số quan tâm của công chúng đối với các rủi ro Vĩ mô và Địa chính trị được tinh chỉnh cho bối cảnh năm 2026 (VD: *Chiến tranh, Giá vàng, Lãi suất, Lừa đảo*).
* `2_feature_engineering_ml.py`: Tiền xử lý tập `Final_Master_Dataset_VN.csv` để đưa vào Machine Learning:
    * Tự động tính toán 9 chỉ báo Phân tích Kỹ thuật (MACD, Bollinger Bands, MA, Momentum).
    * Chia tập dữ liệu Chuỗi thời gian (Time-Series Split) theo tỷ lệ 85% Train / 15% Test để chống rò rỉ dữ liệu (Data Leakage).
    * Áp dụng học đa tạp (Manifold Learning) bằng **Kernel PCA** và **ISOMAP** để giảm chiều dữ liệu, trích xuất đặc trưng phi tuyến tính thay cho UMAP nhằm tránh xung đột thư viện NumPy.

## 🛠️ Cài đặt & Thiết lập

Sao chép (Clone) kho lưu trữ này về máy tính của bạn:
```bash
git clone [https://github.com/Tên-Tài-Khoản-Của-Bạn/Tên-Repo-Của-Bạn.git](https://github.com/Tên-Tài-Khoản-Của-Bạn/Tên-Repo-Của-Bạn.git)
cd Tên-Repo-Của-Bạn
```
Cài đặt các thư viện Python cần thiết thông qua file requirements.txt:

Bash
pip install -r requirements.txt
🚀 Hướng dẫn Sử dụng
Bước 1: Tạo tập dữ liệu Master
Chạy script thu thập dữ liệu để kéo data theo thời gian thực và xây dựng chỉ số VSUI.

Bash
python 1_data_collection.py
(Lưu ý: Hệ thống có tích hợp bẫy lỗi. Nếu Google Trends API trả về lỗi HTTP 429 do bị giới hạn truy cập, script sẽ tự động bỏ qua biến tâm lý và tiếp tục gộp các dữ liệu còn lại để không làm sập chương trình).

Bước 2: Feature Engineering & Giảm chiều dữ liệu
Chạy script thứ 2 để tính toán các chỉ báo kỹ thuật và nén dữ liệu.

Bash
python 2_feature_engineering_ml.py
Kết quả đầu ra sẽ là các tập Train/Test đã được chuẩn hóa, hoàn toàn sẵn sàng để đưa vào các mô hình Ensemble Learning như Random Forest, Gradient Boosting, hoặc XGBoost.

🧠 Ghi chú về Phương pháp luận (Methodology Notes)
Bối cảnh Địa chính trị (2026): Bộ từ khóa (Dictionary) đã được hiệu chỉnh mạnh mẽ so với các bài báo gốc năm 2023 (vốn dùng "Covid-19"). Các từ khóa hiện tại phản ánh chính xác dòng tiền trú ẩn (Giá vàng) và rủi ro địa chính trị thực tế. Việc phân rã rủi ro thành Bất ổn Kinh tế (EU) và Bất ổn Chính sách (EPU) được thực hiện chặt chẽ theo hướng dẫn kiểm định (Audit Guide).

Giảm chiều dữ liệu (Dimensionality Reduction): Thuật toán KernelPCA (nhân RBF) được lựa chọn thay thế cho UMAP nhằm đảm bảo tính ổn định tuyệt đối của hệ thống lõi trong môi trường thực tế (Production), loại bỏ hoàn toàn lỗi xung đột phụ thuộc (dependency hell) với thư viện NumPy 2.x.

🎯 Mini-Challenge dành cho Người xem / Sinh viên
Bạn muốn kiểm tra kỹ năng Kỹ sư Dữ liệu (Data Engineering) của mình?

Mở file 1_data_collection.py.

Đổi tài sản mục tiêu từ Crypto sang các mã cổ phiếu Bluechip của Việt Nam (VD: FPT.VN, SSI.VN).

Đổi khung thời gian (timeframe) sang năm 2024 và chạy script.
Thử thách: Bạn có thể tính và xuất ra giá trị đường Trung bình động 20 ngày (MA20) cho cổ phiếu FPT một cách nhanh nhất không?


📄 Giấy phép (License)
Dự án này được phát hành dưới Giấy phép MIT . Bạn hoàn toàn có quyền clone, tinh chỉnh bộ từ khóa, và sử dụng đường ống dữ liệu này làm nền tảng cho các bài nghiên cứu định lượng của riêng mình.