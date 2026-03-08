import yfinance as yf
import pandas as pd
from pytrends.request import TrendReq
import time

# Khai báo khung thời gian chung
start_date = "2024-01-01"
end_date = "2026-03-01"

# ---------------------------------------------------------
# BƯỚC 1: TẢI DỮ LIỆU GIÁ TÀI SẢN (YAHOO FINANCE)
# ---------------------------------------------------------
print("[1/4] Đang kết nối Yahoo Finance kéo dữ liệu Giá & Vĩ mô...")

# Ký hiệu trên Yahoo Finance cần có đuôi "-USD"
# Nhóm 1: NFT Tokens
nft_tickers = ["ENJ-USD", "MANA-USD", "XTZ-USD", "THETA-USD"] # XTZ là Tezos

# Nhóm 2: DeFi Tokens
defi_tickers = ["AAVE-USD", "BNT-USD", "LINK-USD", "MKR-USD"] # BNT là Bancor

# Nhóm 3: Macro & Crypto Lõi (Theo bài báo)
macro_tickers = ["BTC-USD", "ETH-USD", "CL=F", "GC=F"] # CL=F là dầu thô, GC=F là vàng

# Gộp tất cả danh sách
all_tickers = nft_tickers + defi_tickers + macro_tickers

raw_data = yf.download(all_tickers, start=start_date, end=end_date, progress=False, auto_adjust=False)
df_prices = raw_data['Close']
df_prices.index = df_prices.index.tz_localize(None)
df_prices.index.name = 'Date' 

# ---------------------------------------------------------
# BƯỚC 2: TẢI DỮ LIỆU CHỈ SỐ BẤT ỔN CHÍNH SÁCH (EPU)
# ---------------------------------------------------------
print("[2/4] Đang tải dữ liệu EPU trực tiếp từ server policyuncertainty.com...")
epu_url = "https://policyuncertainty.com/media/All_Daily_Policy_Data.csv"
epu_raw = pd.read_csv(epu_url)

epu_raw['Date'] = pd.to_datetime(epu_raw[['year', 'month', 'day']])
epu_raw.set_index('Date', inplace=True)
df_epu = epu_raw[['daily_policy_index']].rename(columns={'daily_policy_index': 'US_EPU'})
df_epu = df_epu.loc[start_date:end_date]
df_epu.index.name = 'Date'

# ---------------------------------------------------------
# BƯỚC 3: TẢI DỮ LIỆU TÂM LÝ (GOOGLE TRENDS VIỆT NAM)
# ---------------------------------------------------------
"""
    =========================================================================================
    [RESEARCH NOTE] CHỈ SỐ PROXY ĐẠI DIỆN: VIETNAM SEARCH-BASED UNCERTAINTY INDEX (VSUI)
    =========================================================================================
    
    1. BỐI CẢNH NGHIÊN CỨU (RESEARCH CONTEXT):
       - Các nghiên cứu quốc tế thường sử dụng Chỉ số Bất ổn Chính sách Kinh tế (EPU) dựa trên 
         tần suất xuất hiện từ khóa trên báo chí (Baker, Bloom & Davis, 2016).
       - Tuy nhiên, tại Việt Nam, dữ liệu EPU theo ngày (daily) không có sẵn và thiếu liên tục. 
         Đồng thời, thị trường tài chính VN bị chi phối mạnh bởi tâm lý của nhà đầu tư cá nhân.
       - Do đó, mã nguồn này đề xuất sử dụng Dữ liệu hành vi tìm kiếm (Google Trends) làm 
         biến đại diện (Proxy Variable) để đo lường "Đỉnh điểm hoảng loạn" (Peak of Fear).x
    
    2. CÔNG THỨC TÍNH TOÁN (METHODOLOGY):
       Chỉ số VSUI được tính bằng trung bình cộng mức độ quan tâm (Interest Score từ 0-100) 
       của một rổ gồm n từ khóa (keywords) đại diện cho rủi ro vĩ mô và rủi ro thị trường.
       
       Công thức toán học: 
           VSUI_t = (1/n) * Σ (Trend_Score_i,t)
           (Trong đó: t là ngày giao dịch, i là từ khóa thứ i, n là tổng số từ khóa trong rổ)
       
    3. CƠ SỞ LỰA CHỌN TỪ KHÓA (KEYWORD SELECTION RATIONALE):
       - Nhóm Rủi ro Vĩ mô (Macro Risk): "Covid-19", "Lạm phát", "Lãi suất". Đây là các yếu 
         tố ảnh hưởng đến dòng tiền toàn cục (Systematic Risk).
       - Nhóm Rủi ro Niềm tin (Sentiment Risk): "Thao túng", "Lừa đảo". Các từ khóa này 
         thường tăng đột biến khi xảy ra các sự kiện thiên nga đen (Black Swan) trên thị 
         trường Chứng khoán hoặc Crypto tại Việt Nam (Unsystematic Risk).
         
    4. HƯỚNG DẪN TÁI SỬ DỤNG CHO CÁC NGHIÊN CỨU KHÁC (FOR FUTURE RESEARCHERS):
       - Tùy chỉnh rổ từ khóa: Các nhà nghiên cứu có thể thay đổi danh sách `kw_list_vn` 
         để phù hợp với ngành nghiên cứu (VD: Ngành BĐS có thể dùng "Sốt đất", "Đóng băng").
       - Nâng cấp thuật toán: Thay vì tính trung bình cộng (Mean), người đọc có thể áp dụng 
         thuật toán Giảm chiều dữ liệu PCA (Principal Component Analysis) để trích xuất 
         thành phần chính PC1 làm trọng số động (Dynamic Weight) cho VSUI.
    =========================================================================================
"""

print("[3/4] Đang kết nối Google Trends API (Khu vực: VN, Danh mục: Tài chính)...")
pytrends = TrendReq(hl='vi-VN', tz=-420)
kw_list_vn = ["Lãi suất", "Lừa đảo", "Crypto", "Chiến tranh", "Iran", "Venezuela", "Giá vàng"]
combined_trends = pd.DataFrame()
timeframe_str = f'{start_date} {end_date}'

for kw in kw_list_vn:
    try:
        pytrends.build_payload([kw], cat=7, timeframe=timeframe_str, geo='VN', gprop='')
        trends_data = pytrends.interest_over_time()
        
        if 'isPartial' in trends_data.columns:
            trends_data = trends_data.drop(columns=['isPartial'])
            
        if combined_trends.empty:
            combined_trends = trends_data
        else:
            combined_trends = combined_trends.join(trends_data)
        time.sleep(3) 
    except Exception as e:
        print(f"      -> [LỖI] {kw}: API từ chối phản hồi (Code 429 hoặc Lỗi mạng).")

if not combined_trends.empty:
    print("      -> Xử lý đồng bộ thời gian (Resample) và tính chỉ số VSUI...")
    df_trends = combined_trends.resample('D').ffill()
    df_trends['VSUI'] = df_trends.mean(axis=1)
    df_trends.index.name = 'Date'
else:
    print("\n      [CẢNH BÁO MẠNG] Google Trends API đã chặn IP do quá tải (Lỗi 429).")
    print("      -> Hệ thống tự động bỏ qua biến Media Chatter và tiếp tục luồng dữ liệu...")
    df_trends = pd.DataFrame()

# ---------------------------------------------------------
# BƯỚC 4: GỘP (MERGE) MASTER DATASET
# ---------------------------------------------------------
print("[4/4] Thực hiện nối (Merge) đa nguồn và làm sạch cuối cùng...")
if df_trends.empty:
    master_df = df_prices.join(df_epu, how='left')
else:
    master_df = df_prices.join(df_epu, how='left').join(df_trends, how='left')

master_df = master_df.ffill().dropna()

print("\n======================================================")
print(" [HOÀN TẤT] BỘ DỮ LIỆU MASTER ĐÃ SẴN SÀNG! ")
print("======================================================")
print(f"Kích thước tập dữ liệu: {master_df.shape[0]} ngày giao dịch x {master_df.shape[1]} biến đầu vào.")
print(master_df.describe())

final_filename = "Final_Master_Dataset_VN.csv"
master_df.to_csv(final_filename)
print(f"\nLưu thành công tệp: {final_filename}")