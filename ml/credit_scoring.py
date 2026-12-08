import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, roc_auc_score


def parse_berka_date(series):
    return pd.to_datetime('19' + series.astype(str).str.strip().str.zfill(6), format='%Y%m%d')


def agg_tx_features(df_tx, is_90d=True):
    agg = df_tx.groupby('loan_id').agg(
        AvgBalance_90d=('balance', 'mean'),
        MinBalance_90d=('balance', 'min'),
        NegBalanceCount_90d=('is_neg', 'sum'),
        TxCount_90d=('trans_id', 'count'),
        Credits=('credit_amt', 'sum'),
    )
    denom = 3.0 if is_90d else np.maximum(1.0, agg['TxCount_90d'] / 30.0)
    agg['MonthlyIncomeEst'] = agg['Credits'] / denom
    return agg.drop(columns='Credits')


print("Bắt đầu xử lý dữ liệu chấm điểm rủi ro tín dụng...")

# đọc & chuẩn hóa dữ liệu
loan = pd.read_csv('data/berka/loan.csv', sep=';')
account = pd.read_csv('data/berka/account.csv', sep=';')
trans = pd.read_csv('data/berka/trans.csv', sep=';', low_memory=False)
district = pd.read_csv('data/berka/district.csv', sep=';')

loan['loan_date'] = parse_berka_date(loan['date'])
account['account_date'] = parse_berka_date(account['date'])
trans['trans_date'] = parse_berka_date(trans['date'])

district['District_Salary'] = pd.to_numeric(district['A11'].replace('?', 0), errors='coerce').fillna(8000.0)
district['District_Unemp'] = pd.to_numeric(district['A13'].replace('?', 0), errors='coerce').fillna(3.0)

account = account.merge(district[['A1', 'District_Salary', 'District_Unemp']], left_on='district_id', right_on='A1', how='left')
loan = loan.merge(account[['account_id', 'account_date', 'District_Salary', 'District_Unemp']], on='account_id', how='left')
loan['DaysToLoan'] = (loan['loan_date'] - loan['account_date']).dt.days

# Feature Engineering trước ngày vay (chống rò rỉ dữ liệu)
tx = trans[trans['account_id'].isin(loan['account_id'])].merge(
    loan[['loan_id', 'account_id', 'loan_date']], on='account_id'
)
tx = tx[tx['trans_date'] < tx['loan_date']].copy()
tx['is_neg'] = tx['balance'] < 0
tx['credit_amt'] = np.where(tx['type'] == 'PRIJEM', tx['amount'], 0.0)

tx_90d = tx[tx['trans_date'] >= (tx['loan_date'] - pd.Timedelta(days=90))]
feat = agg_tx_features(tx_90d, is_90d=True).combine_first(agg_tx_features(tx, is_90d=False))
feat = feat.reindex(loan['loan_id']).fillna(0).reset_index()

df = loan.rename(columns={
    'amount': 'LoanAmount', 'duration': 'LoanDuration',
    'payments': 'MonthlyPayment', 'status': 'Status'
}).merge(feat, on='loan_id', how='left')

df['DSR'] = np.where(df['MonthlyIncomeEst'] > 0, df['MonthlyPayment'] / df['MonthlyIncomeEst'], 1.0).clip(max=2.5)
df['Default'] = df['Status'].isin(['B', 'D']).astype(int)
print(f"Đã tạo {len(df)} dòng dữ liệu đặc trưng.")
print(f"Số khoản vỡ nợ (B, D): {df['Default'].sum()} ({df['Default'].mean()*100:.2f}%)")

# đánh giá 5-Fold Stratified CV bằng scikit-learn
feature_cols = [
    'DaysToLoan', 'LoanAmount', 'LoanDuration', 'MonthlyPayment',
    'AvgBalance_90d', 'MinBalance_90d', 'NegBalanceCount_90d',
    'TxCount_90d', 'MonthlyIncomeEst', 'DSR',
    'District_Salary', 'District_Unemp'
]
X, y = df[feature_cols].values, df['Default'].values

lr_pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', C=1.0, max_iter=1000, random_state=42))
dt_pipe = DecisionTreeClassifier(max_depth=4, min_samples_split=15, class_weight='balanced', random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n" + "=" * 50)
print("KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH (5-Fold Stratified Cross-Validation):")
lr_mean_auc = 0.0
for idx, (name, model) in enumerate([('Logistic Regression', lr_pipe), ('Decision Tree      ', dt_pipe)], start=1):
    res = cross_validate(model, X, y, cv=cv, scoring=['roc_auc', 'recall', 'precision'])
    if idx == 1:
        lr_mean_auc = res['test_roc_auc'].mean()
    print(f"{idx}. {name}: AUC = {res['test_roc_auc'].mean():.4f} (±{res['test_roc_auc'].std():.4f}) | "
          f"Recall = {res['test_recall'].mean()*100:.1f}% | Precision = {res['test_precision'].mean()*100:.1f}%")
print("=" * 50)

#  Out-of-Fold PD, hiệu chỉnh & phân nhóm rủi ro
pd_scores = cross_val_predict(lr_pipe, X, y, cv=cv, method='predict_proba')[:, 1]
lr_pipe.fit(X, y)  # fit toàn bộ dữ liệu để lấy trọng số đặc trưng

ratio = y.sum() / (len(y) - y.sum())
p_clip = np.clip(pd_scores, 1e-6, 1 - 1e-6)
odds = (p_clip / (1 - p_clip)) * ratio

conds = [pd_scores < 0.25, pd_scores < 0.55]
df['PD_Score'] = np.round(pd_scores, 4)
df['PD_Calibrated'] = np.round(odds / (1 + odds), 4)
df['Risk_Group'] = np.select(conds, ['Rủi ro thấp', 'Rủi ro trung bình'], default='Rủi ro cao')
df['Risk_Order'] = np.select(conds, [1, 2], default=3)
df['Predicted_Default'] = (pd_scores >= 0.5).astype(int)

# xuất CSV cho Power BI
os.makedirs('data/berka', exist_ok=True)
os.makedirs('ml', exist_ok=True)
output_cols = [
    'loan_id', 'account_id', 'LoanAmount', 'LoanDuration', 'MonthlyPayment',
    'DaysToLoan', 'AvgBalance_90d', 'MinBalance_90d', 'NegBalanceCount_90d',
    'DSR', 'Status', 'Default', 'PD_Score', 'PD_Calibrated',
    'Risk_Group', 'Risk_Order', 'Predicted_Default'
]
out_csv = 'data/berka/ml_loan_credit_scoring.csv'
df[output_cols].to_csv(out_csv, index=False, encoding='utf-8-sig')
df[output_cols].to_csv('ml/ml_loan_credit_scoring.csv', index=False, encoding='utf-8-sig')
print(f"\nĐã xuất file kết quả: {out_csv} ({len(df)} dòng).")

summary = df.groupby('Risk_Group').agg(
    So_khoan_vay=('loan_id', 'count'),
    So_khoan_vo_no=('Default', 'sum'),
    Ty_le_vo_no_thuc_te=('Default', 'mean'),
    PD_Trung_Binh=('PD_Score', 'mean'),
    PD_Hieu_Chinh=('PD_Calibrated', 'mean')
).reindex(['Rủi ro thấp', 'Rủi ro trung bình', 'Rủi ro cao'])
for c in ['Ty_le_vo_no_thuc_te', 'PD_Trung_Binh', 'PD_Hieu_Chinh']:
    summary[c] = (summary[c] * 100).round(2).astype(str) + '%'
print("\nPhân bổ rủi ro thực tế:")
print(summary)
print(f"PD hiệu chỉnh bình quân: {df['PD_Calibrated'].mean()*100:.2f}% | Tỷ lệ vỡ nợ thực tế: {y.mean()*100:.2f}%")

# 6. Vẽ biểu đồ ROC & Feature Importance
fpr, tpr, _ = roc_curve(y, pd_scores)
oof_auc = roc_auc_score(y, pd_scores)
weights = np.abs(lr_pipe.named_steps['logisticregression'].coef_[0])
sorted_idx = np.argsort(weights)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'Logistic Regression (OOF AUC = {oof_auc:.3f} | 5-Fold Mean = {lr_mean_auc:.3f})')
ax[0].plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random Guess (AUC = 0.500)')
ax[0].set(xlim=[0.0, 1.0], ylim=[0.0, 1.05], xlabel='False Positive Rate (FPR)',
          ylabel='True Positive Rate (Recall / TPR)', title='Đường cong ROC dự báo vỡ nợ')
ax[0].legend(loc="lower right")
ax[0].grid(True, alpha=0.3)

ax[1].barh(np.array(feature_cols)[sorted_idx], weights[sorted_idx], color='steelblue')
ax[1].set(xlabel='Trọng số ảnh hưởng (|Beta Coefficient|)', title='Mức độ quan trọng của các biến dự báo')
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
fig_path = 'ml/credit_scoring_roc_importance.png'
plt.savefig(fig_path, dpi=150)
print(f"Đã lưu biểu đồ đánh giá: {fig_path}")
