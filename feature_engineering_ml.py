# pip install ta scikit-learn umap-learn

import pandas as pd
import numpy as np
import ta # Thư viện Technical Analysis
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import Isomap
from sklearn.decomposition import KernelPCA  # Đã thay UMAP bằng Kernel PCA
from sklearn.model_selection import train_test_split

print("======================================================")
print(" BƯỚC CUỐI: TIỀN XỬ LÝ & TẠO ĐẶC TRƯNG CHO MACHINE LEARNING ")
print("======================================================\n")

# 1. ĐỌC DỮ LIỆU
print("[1/4] Đang đọc Master Dataset...")
df = pd.read_csv("Final_Master_Dataset_VN.csv", index_col="Date", parse_dates=True)

# Bỏ cột 'Luật tiền ảo' vì toàn số 0 (Nhiễu dữ liệu)
if 'Luật tiền ảo' in df.columns:
    df = df.drop(columns=['Luật tiền ảo'])

# CHỌN ĐỒNG COIN MỤC TIÊU ĐỂ DỰ BÁO
target_coin = 'BTC-USD' 

# 2. TÍNH TOÁN 9 CHỈ BÁO KỸ THUẬT (FEATURE ENGINEERING)
print(f"[2/4] Đang tính toán 9 Chỉ báo Kỹ thuật cho {target_coin}...")

# Khởi tạo các biến Trung bình động (MA) & Động lượng (MTM)
df['MA5'] = df[target_coin].rolling(window=5).mean()
df['MA10'] = df[target_coin].rolling(window=10).mean()
df['MTM5'] = df[target_coin] - df[target_coin].shift(5)
df['MTM10'] = df[target_coin] - df[target_coin].shift(10)
df['EMA5'] = df[target_coin].ewm(span=5, adjust=False).mean()
df['EMA10'] = df[target_coin].ewm(span=10, adjust=False).mean()

# Bollinger Bands (Dải trên UB và Dải dưới LB)
indicator_bb = ta.volatility.BollingerBands(close=df[target_coin], window=20, window_dev=2)
df['UB'] = indicator_bb.bollinger_hband()
df['LB'] = indicator_bb.bollinger_lband()

# MACD
indicator_macd = ta.trend.MACD(close=df[target_coin])
df['MACD'] = indicator_macd.macd()

# TẠO BIẾN MỤC TIÊU (Y): Dự báo giá của ngày HÔM SAU
df['Target_Next_Day_Price'] = df[target_coin].shift(-1)

# Xóa các dòng bị NaN do quá trình tính toán
df_clean = df.dropna()

print(f"      -> Số lượng biến đầu vào hiện tại: {df_clean.shape[1]} biến.")

# 3. CHIA TẬP TRAIN / TEST THEO THỜI GIAN (85% / 15%)
print("\n[3/4] Đang cắt dữ liệu (Data Splitting) thành tập Huấn luyện và Kiểm thử...")
X = df_clean.drop(columns=['Target_Next_Day_Price'])
y = df_clean['Target_Next_Day_Price']

# TUYỆT ĐỐI KHÔNG dùng random split cho chuỗi thời gian. Cắt theo index.
split_index = int(len(df_clean) * 0.85)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

print(f"      -> Kích thước Train (85%): {X_train.shape[0]} ngày.")
print(f"      -> Kích thước Test (15%): {X_test.shape[0]} ngày.")

# 4. GIẢM CHIỀU DỮ LIỆU (ISOMAP & KERNEL PCA)
print("\n[4/4] Áp dụng thuật toán Manifold Learning (ISOMAP & Kernel PCA) để nén dữ liệu...")

# Chuẩn hóa dữ liệu (Bắt buộc trước khi nén)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4.1 Áp dụng ISOMAP (Nén về 2 chiều)
isomap = Isomap(n_components=2)
X_train_isomap = isomap.fit_transform(X_train_scaled)
X_test_isomap = isomap.transform(X_test_scaled)

# 4.2 Áp dụng Kernel PCA thay cho UMAP (Sử dụng nhân RBF phi tuyến tính)
kpca = KernelPCA(n_components=2, kernel='rbf', fit_inverse_transform=True, random_state=42)
X_train_kpca = kpca.fit_transform(X_train_scaled)
X_test_kpca = kpca.transform(X_test_scaled)

print("      -> [THÀNH CÔNG] Đã trích xuất xong các đặc trưng phi tuyến tính bằng ISOMAP và KPCA!")

print("\n======================================================")
print(" DỮ LIỆU ĐÃ HOÀN TOÀN SẴN SÀNG CHO ENSEMBLE LEARNING! ")
print("======================================================")