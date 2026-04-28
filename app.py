import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
from datetime import datetime
from scipy.optimize import minimize_scalar, minimize
import google.generativeai as genai
import io

# ==================== CẤU HÌNH ====================
st.set_page_config(
    page_title="🏭 Dự đoán Năng suất May Mặc",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Custom để tạo hiệu ứng đẹp
st.markdown("""
<style>
    /* Gradient background cho header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        animation: fadeIn 1s ease-in;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Hiệu ứng cho input fields */
    .stNumberInput > div > div > input,
    .stSelectbox > div > div {
        border: 2px solid #e0e0e0;
        border-radius: 8px;
        transition: all 0.3s ease;
    }
    
    .stNumberInput > div > div > input:focus,
    .stSelectbox > div > div:focus {
        border-color: #667eea;
        box-shadow: 0 0 10px rgba(102, 126, 234, 0.3);
    }
    
    /* Hiệu ứng nút Submit */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        font-size: 1.2rem;
        padding: 0.75rem 2rem;
        border: none;
        border-radius: 12px;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
        cursor: pointer;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6);
    }
    
    .stButton > button:active {
        transform: translateY(-1px);
    }
    
    /* Card container cho input */
    .input-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
    
    /* Warning/Error boxes */
    .warning-box {
        background: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .error-box {
        background: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 8px;
        color: white;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    /* Highlight rows */
    .highlight-low {
        background-color: #ffcccc !important;
    }
    
    .highlight-high {
        background-color: #ccffcc !important;
    }
    
    /* Sidebar styling - Modern Card Design */
    [data-testid="stSidebar"] {
        background: #2b3045;
    }
    
    /* Tiêu đề Menu */
    [data-testid="stSidebar"] .stRadio > label {
        color: white;
        font-weight: bold;
        font-size: 1.1rem;
        margin-bottom: 1rem;
    }
    
    /* Container của Radio buttons */
    [data-testid="stSidebar"] .stRadio > div {
        background: transparent;
        padding: 0;
        gap: 0.8rem;
        display: flex;
        flex-direction: column;
    }
    
    /* Mỗi Radio label thành Modern Card */
    [data-testid="stSidebar"] .stRadio label {
        background: rgba(255, 255, 255, 0.1);
        padding: 1rem 1.2rem;
        border-radius: 12px;
        cursor: pointer;
        transition: all 0.3s ease;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    }
    
    /* Text trong thẻ */
    [data-testid="stSidebar"] .stRadio label p {
        color: white !important;
        font-weight: 500;
        font-size: 1rem;
        margin: 0;
    }
    
    /* Hover Effect - Đẩy sang phải & đổi màu nền */
    [data-testid="stSidebar"] .stRadio label:hover {
        background: white;
        transform: translateX(5px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    
    /* Hover Effect - Đổi màu chữ khi hover */
    [data-testid="stSidebar"] .stRadio label:hover p {
        color: #667eea !important;
    }
    
    /* Thẻ được chọn (Active state) */
    [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] {
        background: rgba(102, 126, 234, 0.2);
        border-color: #667eea;
    }
    
    /* Styling cho các elements khác trong sidebar */
    [data-testid="stSidebar"] .element-container {
        color: white;
    }
    
    [data-testid="stSidebar"] h3 {
        color: white;
        font-weight: 600;
    }
    
    [data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# ==================== CONSTANTS ====================
MODEL_PATH = 'model/random_forest_best.pkl'
PIPELINE_PATH = 'data/processed/pipeline_le.pkl'
HISTORY_FILE = 'history_data.csv'
GEMINI_API_KEY = 'AIzaSyC2nOKyBwVjATUEzBxHYHbYSMAe1Q0SRvE'

# Mapping
DEPT_MAP = {
    'May (Sewing)': 'sewing',
    'Hoàn thiện (Finishing)': 'finishing'
}

DAY_MAP = {
    'Thứ Hai': 'Monday',
    'Thứ Ba': 'Tuesday',
    'Thứ Tư': 'Wednesday',
    'Thứ Năm': 'Thursday',
    'Thứ Bảy': 'Saturday',
    'Chủ Nhật': 'Sunday'
}

# ==================== FUNCTIONS ====================

@st.cache_resource
def load_resources():
    """Load model và pipeline"""
    if not os.path.exists(MODEL_PATH):
        st.error(f"Không tìm thấy file model tại {MODEL_PATH}")
        return None, None
    if not os.path.exists(PIPELINE_PATH):
        st.error(f"Không tìm thấy file pipeline tại {PIPELINE_PATH}")
        return None, None
    
    try:
        model = joblib.load(MODEL_PATH)
        pipeline = joblib.load(PIPELINE_PATH)
        return model, pipeline
    except Exception as e:
        st.error(f"Lỗi khi tải model/pipeline: {e}")
        return None, None

def load_history():
    """Load dữ liệu lịch sử từ CSV"""
    if os.path.exists(HISTORY_FILE):
        try:
            df = pd.read_csv(HISTORY_FILE)
            # Kiểm tra nếu file rỗng
            if df.empty:
                return pd.DataFrame()
            return df
        except (pd.errors.EmptyDataError, Exception) as e:
            # File rỗng hoặc lỗi khác, xóa file và tạo mới
            if os.path.exists(HISTORY_FILE):
                os.remove(HISTORY_FILE)
            return pd.DataFrame()
    return pd.DataFrame()

def save_to_history(data_dict):
    """Lưu dữ liệu vào file CSV"""
    df_new = pd.DataFrame([data_dict])
    
    if os.path.exists(HISTORY_FILE):
        try:
            df_existing = pd.read_csv(HISTORY_FILE)
            if df_existing.empty:
                df_combined = df_new
            else:
                df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        except (pd.errors.EmptyDataError, Exception):
            # File rỗng hoặc lỗi, tạo mới
            df_combined = df_new
    else:
        df_combined = df_new
    
    df_combined.to_csv(HISTORY_FILE, index=False)
    return df_combined

def validate_input(data):
    """Kiểm tra dữ liệu đầu vào"""
    warnings = []
    errors = []

    # Kiểm tra logic cứng
    if data['no_of_workers'] <= 0:
        errors.append("❌ Số lượng công nhân phải lớn hơn 0.")
    
    if data['smv'] <= 0:
        errors.append("❌ SMV (Thời gian chuẩn) phải lớn hơn 0.")
        
    if data['targeted_productivity'] > 1.0:
        errors.append("❌ Năng suất mục tiêu không thể vượt quá 1.0 (100%).")

    if errors:
        return errors, warnings

    # Kiểm tra thống kê
    if data['work_in_progress'] > 7100:
        warnings.append(f"⚠️ WIP đang là {data['work_in_progress']}: Cao bất thường (vượt ngưỡng 3-Sigma). Kiểm tra lại xem có bị dồn hàng không.")
    
    if data['incentive'] > 3600:
        warnings.append(f"⚠️ Incentive {data['incentive']} cao hơn mức cao nhất từng ghi nhận (Max: 3600).")
    elif data['incentive'] > 200:
        warnings.append(f"ℹ️ Incentive {data['incentive']} thuộc nhóm rất cao (Top outliers).")

    if data['smv'] > 55:
        warnings.append(f"⚠️ SMV {data['smv']} phút có vẻ quá dài cho một công đoạn may (Max lịch sử: 54.56).")

    if data['targeted_productivity'] > 0.8:
        warnings.append(f"ℹ️ Mục tiêu {data['targeted_productivity']} cao hơn mức cao nhất trong lịch sử (0.8). Đội ngũ sẽ chịu áp lực lớn.")

    avg_ot_per_worker = data['over_time'] / data['no_of_workers'] if data['no_of_workers'] > 0 else 0
    if avg_ot_per_worker > 300:
        warnings.append(f"⚠️ Trung bình mỗi công nhân làm thêm {avg_ot_per_worker:.1f} phút (quá 5 tiếng). Có thể vi phạm luật lao động hoặc nhập sai.")

    if data['idle_men'] > 0 and data['idle_time'] == 0:
        warnings.append("⚠️ Có người nhàn rỗi (Idle Men > 0) nhưng Thời gian nhàn rỗi lại bằng 0. Hãy kiểm tra lại.")
    
    return errors, warnings

def create_gemini_prompt(department, smv, wip, target, incentive, workers, overtime, prediction_result):
    """Tạo prompt cho Gemini khi chưa có lịch sử"""
    prompt = f"""Bạn là một chuyên gia Chuyền trưởng và Quản lý sản xuất trong ngành may mặc (Garment Industry expert).

Tôi có một mô hình AI dự báo năng suất của một đội may.
Dựa trên dữ liệu hiện tại, mô hình dự báo năng suất thực tế (Actual Productivity) sẽ đạt: {prediction_result:.2f} (trên thang 0-1).

Đây là thông số chi tiết của dây chuyền hiện tại:
- Bộ phận (Department): {department}
- Mục tiêu đặt ra (Target Productivity): {target}
- Thời gian chuẩn (SMV): {smv}
- Hàng đang dang dở trên chuyền (Work In Progress - WIP): {wip} sản phẩm
- Số lượng công nhân (Workers): {workers} người
- Tiền thưởng (Incentive): {incentive}
- Thời gian làm thêm (Overtime): {overtime} phút

Lưu ý quan trọng: Dựa trên phân tích dữ liệu lịch sử, các yếu tố ảnh hưởng lớn nhất đến năng suất là: Mục tiêu (Target), WIP, SMV và Incentive.

Nhiệm vụ của bạn: Hãy phân tích các thông số trên và đưa ra 3 nhận xét/giải pháp ngắn gọn, đi thẳng vào vấn đề để cải thiện năng suất ngay lập tức.

Hãy tập trung trả lời các câu hỏi sau trong phần nhận xét:
1. WIP ({wip}) có đang quá cao so với số lượng công nhân ({workers}) gây nghẽn cổ chai không?
2. Mục tiêu ({target}) so với năng suất dự báo ({prediction_result:.2f}) có khả thi không hay đang gây áp lực?
3. Mức Incentive hiện tại có tương xứng để thúc đẩy động lực không?

Trả lời bằng tiếng Việt, văn phong chuyên nghiệp nhưng dễ hiểu cho quản lý phân xưởng."""
    return prompt

def create_comparative_prompt(current_data, prediction, history_df):
    """Tạo prompt so sánh với lịch sử"""
    relevant_history = history_df[
        (history_df['team'] == current_data['team']) & 
        (history_df['department'] == current_data['department'])
    ]
    
    if relevant_history.empty:
        context_str = "Đây là lần đầu tiên ghi nhận dữ liệu cho Đội này. Hãy phân tích dựa trên số liệu hiện tại."
    else:
        last_entry = relevant_history.iloc[-1]
        
        avg_wip = relevant_history['work_in_progress'].tail(5).mean()
        avg_incentive = relevant_history['incentive'].tail(5).mean()
        avg_target = relevant_history['targeted_productivity'].tail(5).mean()
        avg_actual = relevant_history['actual_productivity'].tail(5).mean() if 'actual_productivity' in relevant_history.columns else 0

        wip_delta = current_data['work_in_progress'] - last_entry['work_in_progress']
        wip_trend = "tăng" if wip_delta > 0 else "giảm"
        
        incentive_delta = current_data['incentive'] - last_entry['incentive']
        
        context_str = f"""
Dữ liệu lịch sử của Đội {current_data['team']} (Bộ phận {current_data['department']}):
- So với lần nhập trước: Lượng hàng tồn (WIP) đang {wip_trend} {abs(wip_delta)} đơn vị. Tiền thưởng (Incentive) thay đổi {incentive_delta}.
- Mức trung bình gần đây: WIP trung bình là {avg_wip:.1f}, Incentive trung bình là {avg_incentive:.1f}.
- Hiệu suất trung bình trong quá khứ của đội này thường đạt: {avg_actual:.2f}.
"""

    prompt = f"""
Bạn là chuyên gia tối ưu hóa quy trình sản xuất may mặc (Industrial Engineer).
Tôi cung cấp cho bạn dữ liệu hiện tại và xu hướng lịch sử của một dây chuyền may.

=== DỮ LIỆU HIỆN TẠI (Dự báo năng suất: {prediction:.2f}) ===
- Target: {current_data['targeted_productivity']}
- SMV: {current_data['smv']}
- WIP: {current_data['work_in_progress']}
- Incentive: {current_data['incentive']}
- Overtime: {current_data['over_time']}
- Workers: {current_data['no_of_workers']}

=== BỐI CẢNH LỊCH SỬ & XU HƯỚNG ===
{context_str}

=== YÊU CẦU PHÂN TÍCH ===
Dựa vào sự thay đổi giữa quá khứ và hiện tại, hãy đưa ra 3 lời khuyên hành động:
1. **Đánh giá xu hướng WIP:** Việc thay đổi lượng WIP so với quá khứ có đang gây rủi ro nghẽn chuyền không?
2. **Hiệu quả đầu tư (Incentive):** Mức Incentive hiện tại so với trung bình quá khứ có hợp lý với mức Target đặt ra không?
3. **Dự báo rủi ro:** So sánh Target hiện tại với năng suất trung bình quá khứ, liệu mục tiêu này có quá xa vời (unrealistic)?

Hãy trả lời ngắn gọn, tập trung vào sự thay đổi (tăng/giảm) để giúp quản lý điều chỉnh ngay lập tức.
"""
    return prompt

def get_gemini_response(prompt):
    """Gọi Gemini API"""
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        # Sử dụng gemini-2.5-flash thay vì gemini-pro (deprecated)
        model = genai.GenerativeModel('gemini-2.5-flash-lite')
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Lỗi khi gọi Gemini API: {e}"

# ==================== ADVANCED FEATURES ====================

def predict_single(data_dict, pipeline, model):
    """Dự đoán cho một mẫu dữ liệu"""
    cols_order = [
        'quarter', 'team', 'targeted_productivity', 'smv', 'work_in_progress',
        'over_time', 'incentive', 'idle_time', 'idle_men', 'no_of_style_change', 
        'no_of_workers', 'date_of_month', 'month', 'department', 'day'
    ]
    df = pd.DataFrame([data_dict])[cols_order]
    X_processed = pipeline.transform(df)
    if hasattr(X_processed, 'shape'):
        X_processed_df = pd.DataFrame(X_processed, columns=df.columns)
        return model.predict(X_processed_df)[0]
    return model.predict(X_processed)[0]

def what_if_analysis(base_data, variable_name, var_range, pipeline, model):
    """
    Phân tích What-If: Thay đổi một biến và xem ảnh hưởng đến năng suất
    """
    results = []
    for val in var_range:
        temp_data = base_data.copy()
        temp_data[variable_name] = val
        pred = predict_single(temp_data, pipeline, model)
        results.append({'value': val, 'predicted_productivity': pred})
    return pd.DataFrame(results)

def goal_seek_single_var(base_data, target_productivity, variable_name, var_min, var_max, pipeline, model):
    """
    Goal Seek: Tìm giá trị tối ưu cho một biến để đạt năng suất mong muốn
    """
    def objective(x):
        temp_data = base_data.copy()
        temp_data[variable_name] = x
        pred = predict_single(temp_data, pipeline, model)
        return abs(pred - target_productivity)
    
    result = minimize_scalar(objective, bounds=(var_min, var_max), method='bounded')
    return result.x, result.fun

def goal_seek_multi_var(base_data, target_productivity, pipeline, model):
    """
    Goal Seek: Tìm giá trị tối ưu cho nhiều biến (Incentive, WIP, SMV)
    CẬP NHẬT: Sử dụng Random Search thay vì L-BFGS-B để khắc phục vấn đề kẹt tại chỗ của Random Forest
    """
    # 1. Định nghĩa giới hạn (Bounds)
    bounds = {
        'incentive': (0, 3600),
        'work_in_progress': (0, 7100),
        'smv': (1, 55)
    }
    
    # 2. Tạo lưới tìm kiếm ngẫu nhiên (Random Search)
    # Sử dụng 5000 mẫu để độ chính xác cao hơn
    n_samples = 5000
    
    # Tạo dictionary chứa các cột biến thiên
    np.random.seed(42)  # Để kết quả có thể tái tạo
    random_data = {
        'incentive': np.random.randint(bounds['incentive'][0], bounds['incentive'][1] + 1, n_samples),
        'work_in_progress': np.random.randint(bounds['work_in_progress'][0], bounds['work_in_progress'][1] + 1, n_samples),
        'smv': np.random.uniform(bounds['smv'][0], bounds['smv'][1], n_samples)
    }
    
    # 3. Chuẩn bị DataFrame cho batch prediction
    # Lấy thứ tự cột chuẩn
    cols_order = [
        'quarter', 'team', 'targeted_productivity', 'smv', 'work_in_progress',
        'over_time', 'incentive', 'idle_time', 'idle_men', 'no_of_style_change', 
        'no_of_workers', 'date_of_month', 'month', 'department', 'day'
    ]
    
    # Tạo DataFrame từ random data
    search_df = pd.DataFrame(random_data)
    
    # Điền các giá trị cố định từ base_data vào các cột còn thiếu
    for col in cols_order:
        if col not in search_df.columns:
            search_df[col] = base_data[col]
            
    # Sắp xếp đúng thứ tự cột
    search_df = search_df[cols_order]
    
    # 4. Dự đoán hàng loạt (Nhanh hơn nhiều so với loop)
    try:
        X_processed = pipeline.transform(search_df)
        
        if hasattr(X_processed, 'shape'):
            X_processed_df = pd.DataFrame(X_processed, columns=search_df.columns)
            predictions = model.predict(X_processed_df)
        else:
            predictions = model.predict(X_processed)
            
        # 5. Tìm kết quả tốt nhất
        # Tính khoảng cách tới target
        diffs = np.abs(predictions - target_productivity)
        
        # Lấy vị trí có sai số nhỏ nhất
        best_idx = np.argmin(diffs)
        
        best_row = search_df.iloc[best_idx]
        best_pred = predictions[best_idx]
        
        optimal_values = {
            'incentive': float(best_row['incentive']),
            'work_in_progress': float(best_row['work_in_progress']),
            'smv': float(best_row['smv'])
        }
        
        return optimal_values, float(best_pred)
        
    except Exception as e:
        # Fallback nếu có lỗi, trả về giá trị hiện tại
        st.error(f"Lỗi tối ưu hóa: {e}")
        return {
            'incentive': base_data['incentive'],
            'work_in_progress': base_data['work_in_progress'],
            'smv': base_data['smv']
        }, 0.0

def process_batch_file(df_upload, pipeline, model):
    """
    Xử lý batch prediction từ file upload
    """
    # Mapping tên cột (linh hoạt với các tên khác nhau)
    column_mapping = {
        'quarter': ['quarter', 'quy', 'Quarter'],
        'team': ['team', 'doi', 'Team', 'Đội'],
        'targeted_productivity': ['targeted_productivity', 'target', 'Target', 'muc_tieu'],
        'smv': ['smv', 'SMV', 'standard_minute_value'],
        'work_in_progress': ['work_in_progress', 'wip', 'WIP', 'Work_in_progress'],
        'over_time': ['over_time', 'overtime', 'Overtime', 'lam_them_gio'],
        'incentive': ['incentive', 'Incentive', 'tien_thuong'],
        'idle_time': ['idle_time', 'Idle_time', 'thoi_gian_ranh'],
        'idle_men': ['idle_men', 'Idle_men', 'nguoi_ranh'],
        'no_of_style_change': ['no_of_style_change', 'style_change', 'Style_change'],
        'no_of_workers': ['no_of_workers', 'workers', 'Workers', 'so_cong_nhan'],
        'date_of_month': ['date_of_month', 'date', 'Date', 'ngay'],
        'month': ['month', 'Month', 'thang'],
        'department': ['department', 'Department', 'bo_phan'],
        'day': ['day', 'Day', 'thu']
    }
    
    # Rename columns theo mapping
    for target_col, possible_names in column_mapping.items():
        for name in possible_names:
            if name in df_upload.columns and target_col not in df_upload.columns:
                df_upload = df_upload.rename(columns={name: target_col})
                break
    
    # Kiểm tra các cột bắt buộc
    required_cols = list(column_mapping.keys())
    missing_cols = [col for col in required_cols if col not in df_upload.columns]
    
    if missing_cols:
        raise ValueError(f"Thiếu các cột: {', '.join(missing_cols)}")
    
    # Chuẩn bị dữ liệu
    cols_order = [
        'quarter', 'team', 'targeted_productivity', 'smv', 'work_in_progress',
        'over_time', 'incentive', 'idle_time', 'idle_men', 'no_of_style_change', 
        'no_of_workers', 'date_of_month', 'month', 'department', 'day'
    ]
    
    df_processed = df_upload[cols_order].copy()
    
    # Transform và predict
    X_processed = pipeline.transform(df_processed)
    if hasattr(X_processed, 'shape'):
        X_processed_df = pd.DataFrame(X_processed, columns=df_processed.columns)
        predictions = model.predict(X_processed_df)
    else:
        predictions = model.predict(X_processed)
    
    # Thêm cột kết quả
    df_upload['Predicted_Productivity'] = predictions
    
    return df_upload

def highlight_productivity(val):
    """Tô màu cho cột Predicted_Productivity"""
    if pd.isna(val):
        return ''
    if val < 0.5:
        return 'background-color: #ffcccc'  # Đỏ nhạt
    elif val > 0.8:
        return 'background-color: #ccffcc'  # Xanh nhạt
    return ''

# ==================== MAIN APP ====================

# Load model và pipeline
model, pipeline = load_resources()

# Header với hiệu ứng
st.markdown("""
<div class="main-header">
    <h1>🏭 Hệ Thống Dự Đoán Năng Suất May Mặc</h1>
    <p style="font-size: 1.1rem; margin-top: 0.5rem;">Powered by AI & Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# Initialize session state
if 'history_df' not in st.session_state:
    st.session_state.history_df = load_history()

if 'show_warning' not in st.session_state:
    st.session_state.show_warning = False

if 'current_input' not in st.session_state:
    st.session_state.current_input = None

if 'validation_result' not in st.session_state:
    st.session_state.validation_result = None

if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None

if 'gemini_response' not in st.session_state:
    st.session_state.gemini_response = None

# ==================== SIDEBAR NAVIGATION ====================
with st.sidebar:
    st.markdown("### 📋 Menu Chức Năng")
    st.markdown("---")
    
    page = st.radio(
        "Chọn chức năng:",
        ["🏠 Dự Đoán Chính", "🔍 What-If Analysis", "🎯 Goal Seek", "📂 Batch Prediction"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("💡 **Hướng dẫn:**")
    
    if page == "🏠 Dự Đoán Chính":
        st.markdown('<p style="color: white; font-size: 0.9rem;">Nhập thông tin sản xuất và nhận kết quả dự đoán tức thì.</p>', unsafe_allow_html=True)
    elif page == "🔍 What-If Analysis":
        st.markdown('<p style="color: white; font-size: 0.9rem;">Xem năng suất thay đổi khi điều chỉnh một biến số.</p>', unsafe_allow_html=True)
    elif page == "🎯 Goal Seek":
        st.markdown('<p style="color: white; font-size: 0.9rem;">Tìm giá trị tối ưu cho các biến để đạt mục tiêu.</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p style="color: white; font-size: 0.9rem;">Upload file CSV/Excel để dự đoán hàng loạt.</p>', unsafe_allow_html=True)

# Form nhập liệu
if model and pipeline:
    with st.form("prediction_form"):
        st.markdown("### 📝 Nhập Thông Tin Sản Xuất")
        col1, col2 = st.columns(2)
        
        with col1:
            quarter = st.number_input('🗓️ Quý (Quarter 1-5)', min_value=1, max_value=5, value=1, step=1)
            department_vi = st.selectbox('🏢 Bộ phận (Department)', list(DEPT_MAP.keys()))
            day_vi = st.selectbox('📅 Thứ (Day)', list(DAY_MAP.keys()))
            team = st.number_input('👥 Đội (Team)', min_value=1, value=1, step=1)
            targeted_productivity = st.number_input('🎯 Năng suất mục tiêu (0.0-1.0)', min_value=0.0, max_value=1.0, value=0.8, step=0.01)
            smv = st.number_input('⏱️ SMV (Standard Minute Value)', min_value=0.0, value=15.0, step=0.1)
            work_in_progress = st.number_input('📦 Công việc đang làm (WIP)', min_value=0, value=500, step=1)
            over_time = st.number_input('⏰ Làm thêm giờ (Over time - phút)', min_value=0, value=0, step=1)

        with col2:
            incentive = st.number_input('💰 Tiền thưởng (Incentive)', min_value=0, value=0, step=1)
            idle_time = st.number_input('⏸️ Thời gian nhàn rỗi (Idle time)', min_value=0.0, value=0.0, step=0.1)
            idle_men = st.number_input('😴 Số người nhàn rỗi (Idle men)', min_value=0, value=0, step=1)
            no_of_style_change = st.number_input('🔄 Số lần đổi kiểu (Style change)', min_value=0, value=0, step=1)
            no_of_workers = st.number_input('👷 Số công nhân (No of workers)', min_value=1, value=30, step=1)
            date_of_month = st.number_input('📆 Ngày trong tháng (Date)', min_value=1, max_value=31, value=1, step=1)
            month = st.number_input('📅 Tháng (Month)', min_value=1, max_value=12, value=1, step=1)

        submitted = st.form_submit_button("🚀 DỰ ĐOÁN NĂNG SUẤT", type="primary", use_container_width=True)

        if submitted:
            # Reset gemini response khi bắt đầu dự đoán mới
            st.session_state.gemini_response = None
            
            # Chuẩn bị dữ liệu
            data = {
                'quarter': int(quarter),
                'team': int(team),
                'targeted_productivity': float(targeted_productivity),
                'smv': float(smv),
                'work_in_progress': int(work_in_progress),
                'over_time': int(over_time),
                'incentive': int(incentive),
                'idle_time': float(idle_time),
                'idle_men': int(idle_men),
                'no_of_style_change': int(no_of_style_change),
                'no_of_workers': int(no_of_workers),
                'date_of_month': int(date_of_month),
                'month': int(month),
                'department': DEPT_MAP[department_vi],
                'day': DAY_MAP[day_vi]
            }
            
            # Validate input
            errors, warnings = validate_input(data)
            
            st.session_state.current_input = data
            st.session_state.validation_result = (errors, warnings)
            
            if errors or warnings:
                st.session_state.show_warning = True
            else:
                st.session_state.show_warning = False

    # Hiển thị cảnh báo và nút xử lý
    if st.session_state.show_warning and st.session_state.validation_result:
        errors, warnings = st.session_state.validation_result
        
        if errors:
            st.markdown('<div class="error-box">', unsafe_allow_html=True)
            st.error("### ❌ LỖI NGHIÊM TRỌNG")
            for err in errors:
                st.write(err)
            st.markdown('</div>', unsafe_allow_html=True)
        
        if warnings:
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.warning("### ⚠️ CẢNH BÁO")
            for warn in warnings:
                st.write(warn)
            st.markdown('</div>', unsafe_allow_html=True)
        
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            if st.button("🔄 Nhập lại", type="secondary", use_container_width=True):
                st.session_state.show_warning = False
                st.session_state.current_input = None
                st.session_state.validation_result = None
                st.rerun()
        
        with col_btn2:
            if st.button("✅ Tiếp tục", type="primary", use_container_width=True):
                st.session_state.show_warning = False
                # Xử lý tiếp
                
    # Xử lý dự đoán khi không có cảnh báo hoặc người dùng chọn Tiếp tục
    if st.session_state.current_input and not st.session_state.show_warning:
        data = st.session_state.current_input
        
        # Tạo DataFrame để dự đoán
        df_pred = pd.DataFrame([data])
        cols_order = [
            'quarter', 'team', 'targeted_productivity', 'smv', 'work_in_progress',
            'over_time', 'incentive', 'idle_time', 'idle_men', 'no_of_style_change', 
            'no_of_workers', 'date_of_month', 'month', 'department', 'day'
        ]
        df_pred = df_pred[cols_order]
        
        try:
            with st.spinner('🔮 Đang dự đoán...'):
                # Tiền xử lý và dự đoán
                X_processed = pipeline.transform(df_pred)
                
                # Chuyển lại thành DataFrame với tên cột để tránh warning
                if hasattr(X_processed, 'shape'):
                    X_processed_df = pd.DataFrame(X_processed, columns=df_pred.columns)
                    prediction = model.predict(X_processed_df)[0]
                else:
                    prediction = model.predict(X_processed)[0]
                
                # Hiển thị kết quả dự đoán
                st.markdown("---")
                col_res1, col_res2, col_res3 = st.columns([1,2,1])
                with col_res2:
                    st.success(f"### 🎯 Kết quả dự đoán: **{prediction:.4f}**")
                
                # Lưu vào history
                data['actual_productivity'] = prediction
                data['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                st.session_state.history_df = save_to_history(data)
                
                # Tạo prompt cho Gemini
                if len(st.session_state.history_df) == 1:
                    prompt = create_gemini_prompt(
                        department=data['department'],
                        smv=data['smv'],
                        wip=data['work_in_progress'],
                        target=data['targeted_productivity'],
                        incentive=data['incentive'],
                        workers=data['no_of_workers'],
                        overtime=data['over_time'],
                        prediction_result=prediction
                    )
                else:
                    prompt = create_comparative_prompt(data, prediction, st.session_state.history_df)
                
                # Gọi Gemini AI
                with st.spinner('🤖 AI đang phân tích...'):
                    gemini_response = get_gemini_response(prompt)
                    # Lưu vào session state để hiển thị persistent
                    st.session_state.gemini_response = gemini_response
                
                # Reset state
                st.session_state.current_input = None
                st.session_state.validation_result = None
                
        except Exception as e:
            st.error(f"Lỗi trong quá trình xử lý hoặc dự đoán: {e}")

    # ==================== CONTENT BASED ON PAGE SELECTION ====================
    
    # PAGE 1: DỰ ĐOÁN CHÍNH
    if page == "🏠 Dự Đoán Chính":
        # Hiển thị phân tích từ AI (persistent)
        if st.session_state.gemini_response:
            st.markdown("---")
            st.info(f"### 🧠 Phân Tích Từ AI Expert\n\n{st.session_state.gemini_response}")
        
        # Hiển thị bảng lịch sử
        st.markdown("---")
        st.markdown("### 📊 Lịch Sử Dự Đoán")
        
        if not st.session_state.history_df.empty:
            st.dataframe(
                st.session_state.history_df,
                use_container_width=True,
                height=400
            )
        else:
            st.info("Chưa có dữ liệu lịch sử. Hãy thực hiện dự đoán đầu tiên!")
    
    # PAGE 2: WHAT-IF ANALYSIS
    elif page == "🔍 What-If Analysis":
        st.markdown("#### 🔍 Phân Tích What-If (Giả Định)")
        st.info("Xem năng suất thay đổi như thế nào khi điều chỉnh một biến số, giữ nguyên các biến khác.")
        
        # Kiểm tra có dữ liệu từ form chính không
        if 'last_prediction_data' not in st.session_state:
            st.session_state.last_prediction_data = None
        
        # Lưu dữ liệu cuối cùng từ prediction
        if st.session_state.history_df is not None and not st.session_state.history_df.empty:
            last_row = st.session_state.history_df.iloc[-1].to_dict()
            st.session_state.last_prediction_data = last_row
        
        if st.session_state.last_prediction_data:
            col_wi1, col_wi2 = st.columns([1, 2])
            
            with col_wi1:
                variable_options = {
                    'Tiền thưởng (Incentive)': 'incentive',
                    'Làm thêm giờ (Overtime)': 'over_time',
                    'Hàng đang làm (WIP)': 'work_in_progress',
                    'Thời gian chuẩn (SMV)': 'smv'
                }
                
                selected_var_name = st.selectbox(
                    "Chọn biến để phân tích:",
                    list(variable_options.keys())
                )
                selected_var = variable_options[selected_var_name]
                
                # Thiết lập range cho từng biến
                var_ranges = {
                    'incentive': (0, 500, 10),
                    'over_time': (0, 15000, 500),
                    'work_in_progress': (0, 5000, 100),
                    'smv': (1, 55, 1)
                }
                
                min_val, max_val, step = var_ranges[selected_var]
                current_val = st.session_state.last_prediction_data.get(selected_var, min_val)
                
                range_min = st.number_input("Giá trị tối thiểu:", value=min_val, min_value=0)
                range_max = st.number_input("Giá trị tối đa:", value=max_val, min_value=1)
                num_points = st.slider("Số điểm phân tích:", min_value=10, max_value=50, value=20)
                
                if st.button("📊 Chạy Phân Tích", key="whatif_btn"):
                    with st.spinner("Đang phân tích..."):
                        var_range = np.linspace(range_min, range_max, num_points)
                        base_data = st.session_state.last_prediction_data.copy()
                        
                        # Loại bỏ các cột không cần thiết
                        for col in ['actual_productivity', 'timestamp', 'Predicted_Productivity']:
                            if col in base_data:
                                del base_data[col]
                        
                        results_df = what_if_analysis(base_data, selected_var, var_range, pipeline, model)
                        st.session_state.whatif_results = results_df
                        st.session_state.whatif_var_name = selected_var_name
            
            with col_wi2:
                if 'whatif_results' in st.session_state and st.session_state.whatif_results is not None:
                    st.markdown(f"**Biểu đồ: Năng suất theo {st.session_state.whatif_var_name}**")
                    
                    chart_data = st.session_state.whatif_results.set_index('value')
                    st.line_chart(chart_data, use_container_width=True, height=400)
                    
                    # Thống kê
                    col_stat1, col_stat2, col_stat3 = st.columns(3)
                    with col_stat1:
                        st.metric("Năng suất Min", f"{chart_data['predicted_productivity'].min():.4f}")
                    with col_stat2:
                        st.metric("Năng suất Max", f"{chart_data['predicted_productivity'].max():.4f}")
                    with col_stat3:
                        st.metric("Năng suất TB", f"{chart_data['predicted_productivity'].mean():.4f}")
        else:
            st.warning("⚠️ Vui lòng thực hiện ít nhất một lần dự đoán ở Form chính trước khi sử dụng tính năng này.")
    
    # PAGE 3: GOAL SEEK
    elif page == "🎯 Goal Seek":
        st.markdown("#### 🎯 Tối Ưu Hóa Mục Tiêu (Goal Seek)")
        st.info("Tìm giá trị tối ưu cho các biến để đạt được mức năng suất mong muốn.")
        
        if st.session_state.last_prediction_data:
            col_gs1, col_gs2 = st.columns([1, 1])
            
            with col_gs1:
                target_productivity = st.number_input(
                    "🎯 Nhập năng suất mong muốn (0.0 - 1.0):",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.85,
                    step=0.01
                )
                
                optimize_mode = st.radio(
                    "Chế độ tối ưu:",
                    ["Tối ưu một biến", "Tối ưu đa biến (Incentive, WIP, SMV)"]
                )
                
                if optimize_mode == "Tối ưu một biến":
                    single_var_options = {
                        'Tiền thưởng (Incentive)': ('incentive', 0, 3600),
                        'Hàng đang làm (WIP)': ('work_in_progress', 0, 7100),
                        'Thời gian chuẩn (SMV)': ('smv', 1, 55)
                    }
                    
                    selected_opt_var = st.selectbox(
                        "Chọn biến để tối ưu:",
                        list(single_var_options.keys()),
                        key="goalseek_var"
                    )
                
                if st.button("🔍 Tìm Giá Trị Tối Ưu", key="goalseek_btn"):
                    with st.spinner("Đang tính toán..."):
                        base_data = st.session_state.last_prediction_data.copy()
                        
                        # Loại bỏ các cột không cần thiết
                        for col in ['actual_productivity', 'timestamp', 'Predicted_Productivity']:
                            if col in base_data:
                                del base_data[col]
                        
                        if optimize_mode == "Tối ưu một biến":
                            var_name, var_min, var_max = single_var_options[selected_opt_var]
                            optimal_val, error = goal_seek_single_var(
                                base_data, target_productivity, var_name, var_min, var_max, pipeline, model
                            )
                            
                            # Tính năng suất đạt được
                            temp_data = base_data.copy()
                            temp_data[var_name] = optimal_val
                            achieved = predict_single(temp_data, pipeline, model)
                            
                            st.session_state.goalseek_results = {
                                'mode': 'single',
                                'variable': selected_opt_var,
                                'var_name': var_name,
                                'optimal_value': optimal_val,
                                'current_value': base_data[var_name],
                                'target': target_productivity,
                                'achieved': achieved
                            }
                        else:
                            optimal_values, achieved = goal_seek_multi_var(
                                base_data, target_productivity, pipeline, model
                            )
                            
                            st.session_state.goalseek_results = {
                                'mode': 'multi',
                                'optimal_values': optimal_values,
                                'current_values': {
                                    'incentive': base_data['incentive'],
                                    'work_in_progress': base_data['work_in_progress'],
                                    'smv': base_data['smv']
                                },
                                'target': target_productivity,
                                'achieved': achieved
                            }
            
            with col_gs2:
                if 'goalseek_results' in st.session_state and st.session_state.goalseek_results:
                    results = st.session_state.goalseek_results
                    
                    st.markdown("### 📋 Kết Quả Tối Ưu")
                    
                    if results['mode'] == 'single':
                        st.success(f"**{results['variable']}**")
                        
                        col_r1, col_r2 = st.columns(2)
                        with col_r1:
                            st.metric("Giá trị hiện tại", f"{results['current_value']:.2f}")
                        with col_r2:
                            delta = results['optimal_value'] - results['current_value']
                            st.metric("Giá trị tối ưu", f"{results['optimal_value']:.2f}", delta=f"{delta:+.2f}")
                        
                        col_r3, col_r4 = st.columns(2)
                        with col_r3:
                            st.metric("Năng suất mục tiêu", f"{results['target']:.4f}")
                        with col_r4:
                            st.metric("Năng suất đạt được", f"{results['achieved']:.4f}")
                        
                        if abs(results['achieved'] - results['target']) < 0.01:
                            st.success("✅ Có thể đạt được mục tiêu!")
                        else:
                            st.warning(f"⚠️ Chênh lệch: {abs(results['achieved'] - results['target']):.4f}")
                    
                    else:  # Multi-variable
                        st.success("**Tối ưu đa biến (Incentive, WIP, SMV)**")
                        
                        opt_df = pd.DataFrame({
                            'Biến': ['Incentive', 'WIP', 'SMV'],
                            'Giá trị hiện tại': [
                                results['current_values']['incentive'],
                                results['current_values']['work_in_progress'],
                                results['current_values']['smv']
                            ],
                            'Giá trị tối ưu': [
                                results['optimal_values']['incentive'],
                                results['optimal_values']['work_in_progress'],
                                results['optimal_values']['smv']
                            ]
                        })
                        opt_df['Thay đổi'] = opt_df['Giá trị tối ưu'] - opt_df['Giá trị hiện tại']
                        
                        st.dataframe(opt_df, use_container_width=True, hide_index=True)
                        
                        col_m1, col_m2 = st.columns(2)
                        with col_m1:
                            st.metric("Năng suất mục tiêu", f"{results['target']:.4f}")
                        with col_m2:
                            st.metric("Năng suất đạt được", f"{results['achieved']:.4f}")
                        
                        if abs(results['achieved'] - results['target']) < 0.02:
                            st.success("✅ Có thể đạt được mục tiêu với các điều chỉnh trên!")
                        else:
                            st.warning(f"⚠️ Chênh lệch: {abs(results['achieved'] - results['target']):.4f}. Mục tiêu có thể khó đạt với giới hạn hiện tại.")
        else:
            st.warning("⚠️ Vui lòng thực hiện ít nhất một lần dự đoán ở Form chính trước khi sử dụng tính năng này.")
    
    # PAGE 4: BATCH PREDICTION
    elif page == "📂 Batch Prediction":
        st.markdown("#### 📂 Dự Báo Hàng Loạt (Batch Prediction)")
        st.info("Upload file CSV/Excel chứa dữ liệu nhiều tổ đội để dự đoán hàng loạt.")
        
        # Hiển thị template
        with st.expander("📋 Xem cấu trúc file mẫu"):
            template_data = {
                'quarter': [1, 2],
                'team': [1, 2],
                'targeted_productivity': [0.8, 0.75],
                'smv': [15.0, 20.0],
                'work_in_progress': [500, 800],
                'over_time': [1000, 2000],
                'incentive': [50, 100],
                'idle_time': [0, 0],
                'idle_men': [0, 0],
                'no_of_style_change': [0, 1],
                'no_of_workers': [30, 35],
                'date_of_month': [1, 15],
                'month': [1, 2],
                'department': ['sewing', 'finishing'],
                'day': ['Monday', 'Tuesday']
            }
            template_df = pd.DataFrame(template_data)
            st.dataframe(template_df, use_container_width=True, hide_index=True)
            
            # Download template
            csv_template = template_df.to_csv(index=False)
            st.download_button(
                label="📥 Tải file mẫu (CSV)",
                data=csv_template,
                file_name="template_batch_prediction.csv",
                mime="text/csv"
            )
        
        # Upload file
        uploaded_file = st.file_uploader(
            "Chọn file để upload:",
            type=['csv', 'xlsx', 'xls'],
            key="batch_uploader"
        )
        
        if uploaded_file is not None:
            try:
                # Đọc file
                if uploaded_file.name.endswith('.csv'):
                    df_upload = pd.read_csv(uploaded_file)
                else:
                    df_upload = pd.read_excel(uploaded_file)
                
                st.success(f"✅ Đã tải lên {len(df_upload)} dòng dữ liệu")
                st.dataframe(df_upload.head(), use_container_width=True)
                
                if st.button("🚀 Chạy Dự Đoán Hàng Loạt", key="batch_predict_btn"):
                    with st.spinner("Đang xử lý..."):
                        try:
                            result_df = process_batch_file(df_upload.copy(), pipeline, model)
                            st.session_state.batch_results = result_df
                            st.success(f"✅ Hoàn thành dự đoán cho {len(result_df)} dòng!")
                        except ValueError as ve:
                            st.error(f"❌ Lỗi dữ liệu: {ve}")
                        except Exception as e:
                            st.error(f"❌ Lỗi xử lý: {e}")
                
                # Hiển thị kết quả
                if 'batch_results' in st.session_state and st.session_state.batch_results is not None:
                    st.markdown("### 📊 Kết Quả Dự Đoán")
                    
                    result_df = st.session_state.batch_results
                    
                    # Thống kê tổng quan
                    col_b1, col_b2, col_b3, col_b4 = st.columns(4)
                    with col_b1:
                        st.metric("Tổng số dòng", len(result_df))
                    with col_b2:
                        low_count = len(result_df[result_df['Predicted_Productivity'] < 0.5])
                        st.metric("Năng suất thấp (<0.5)", low_count, delta_color="inverse")
                    with col_b3:
                        mid_count = len(result_df[(result_df['Predicted_Productivity'] >= 0.5) & (result_df['Predicted_Productivity'] <= 0.8)])
                        st.metric("Năng suất trung bình", mid_count)
                    with col_b4:
                        high_count = len(result_df[result_df['Predicted_Productivity'] > 0.8])
                        st.metric("Năng suất cao (>0.8)", high_count)
                    
                    # Hiển thị bảng với highlight
                    styled_df = result_df.style.applymap(
                        highlight_productivity, 
                        subset=['Predicted_Productivity']
                    ).format({'Predicted_Productivity': '{:.4f}'})
                    
                    st.dataframe(styled_df, use_container_width=True, height=400)
                    
                    # Download kết quả
                    csv_result = result_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Tải xuống kết quả (CSV)",
                        data=csv_result,
                        file_name="batch_prediction_results.csv",
                        mime="text/csv",
                        key="download_batch_results"
                    )
                    
            except Exception as e:
                st.error(f"❌ Lỗi khi đọc file: {e}")
                st.info("💡 Vui lòng kiểm tra format file và thử lại.")
