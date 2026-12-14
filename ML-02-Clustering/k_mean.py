# k_mean.py
# หน้าที่ (ขั้นที่ 3): สอนโมเดล K-Means ให้แบ่งข้อมูลเป็นกลุ่ม
# ค่า K ตั้งเท่าจำนวนคลาสจริง (เปลี่ยนได้ด้วย environment variable K=...)
# ผลลัพธ์: results/kmeans_labels.csv, results/kmeans_info.csv

import os  # ใช้จัดการ path และอ่าน environment variable

import pandas as pd  # ใช้จัดการตาราง
from sklearn.cluster import KMeans  # โมเดล K-Means

RESULT_DIR = "results"  # โฟลเดอร์ผลลัพธ์


def main():  # ฟังก์ชันหลักของไฟล์
    X = pd.read_csv(os.path.join(RESULT_DIR, "X_processed.csv"))  # อ่านฟีเจอร์ที่เตรียมแล้ว
    y = pd.read_csv(os.path.join(RESULT_DIR, "y.csv"))["label"]  # อ่าน label (ใช้นับจำนวนคลาส)

    k = int(os.environ.get("K", y.nunique()))  # K = ค่าที่ผู้ใช้ตั้ง ถ้าไม่ตั้งใช้จำนวนคลาสจริง
    model = KMeans(n_clusters=k, n_init=10, random_state=42)  # สร้างโมเดล (สุ่มจุดเริ่มต้น 10 รอบ เลือกรอบที่ดีที่สุด)
    pred = model.fit_predict(X)  # เรียนรู้และทำนายว่าแต่ละแถวอยู่กลุ่มไหน

    pd.DataFrame({"cluster": pred}).to_csv(os.path.join(RESULT_DIR, "kmeans_labels.csv"), index=False)  # บันทึกกลุ่มของแต่ละแถว
    pd.DataFrame([{"k": k, "inertia": model.inertia_, "n_iter": model.n_iter_}]).to_csv(
        os.path.join(RESULT_DIR, "kmeans_info.csv"), index=False)  # บันทึกข้อมูลสรุปของโมเดล (k, inertia, จำนวนรอบ)

    print(f"K-Means k={k}, inertia={model.inertia_:.2f}, iterations={model.n_iter_}")  # แสดงสรุปผล
    print("cluster sizes:\n", pd.Series(pred).value_counts().sort_index())  # แสดงขนาดของแต่ละกลุ่ม


if __name__ == "__main__":  # รัน main() เมื่อสั่งรันไฟล์นี้โดยตรง
    main()
