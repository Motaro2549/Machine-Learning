# tune_kmean.py
# หน้าที่ (ขั้นที่ 5): ปรับจูนค่า K โดยลอง k = 2..10 แล้วเลือก k ที่ silhouette สูงสุด
# จากนั้นสอนโมเดลใหม่ด้วย k ที่ดีที่สุด
# ผลลัพธ์: results/tune_kmean.csv, best_k.csv, kmeans_best_labels.csv, evaluation_best.csv

import os  # ใช้จัดการ path

import pandas as pd  # ใช้จัดการตาราง
from sklearn.cluster import KMeans  # โมเดล K-Means

from evaluation import evaluate  # นำฟังก์ชันวัดผลจาก evaluation.py มาใช้ซ้ำ

RESULT_DIR = "results"  # โฟลเดอร์ผลลัพธ์
K_RANGE = range(2, 11)  # ช่วง k ที่จะลอง (2 ถึง 10)


def main():  # ฟังก์ชันหลักของไฟล์
    X = pd.read_csv(os.path.join(RESULT_DIR, "X_processed.csv"))  # อ่านฟีเจอร์
    y = pd.read_csv(os.path.join(RESULT_DIR, "y.csv"))["label"]  # อ่าน label จริง

    rows = []  # ลิสต์เก็บผลของแต่ละ k
    for k in K_RANGE:  # วนลองทีละ k
        model = KMeans(n_clusters=k, n_init=10, random_state=42)  # สร้างโมเดลด้วย k ตัวนี้
        pred = model.fit_predict(X)  # สอนและทำนายกลุ่ม
        row = {"k": k, "inertia": model.inertia_}  # เก็บ k และ inertia (ใช้ทำกราฟ elbow)
        row.update(evaluate(X, y, pred))  # เพิ่มตัวชี้วัดทั้งหมดเข้าไป
        rows.append(row)  # เก็บผลของ k นี้
        print(f"k={k:2d} inertia={model.inertia_:12.1f} silhouette={row['silhouette']:.4f} "
              f"ARI={row['ARI']:.4f}")  # แสดงผลสั้นๆ ของแต่ละ k

    table = pd.DataFrame(rows)  # รวมผลทุก k เป็นตาราง
    table.to_csv(os.path.join(RESULT_DIR, "tune_kmean.csv"), index=False)  # บันทึกตารางผล

    best_k = int(table.loc[table["silhouette"].idxmax(), "k"])  # เลือก k ที่ silhouette สูงสุด
    print("best k (silhouette):", best_k)  # แสดง k ที่ดีที่สุด
    pd.DataFrame([{"best_k": best_k}]).to_csv(os.path.join(RESULT_DIR, "best_k.csv"), index=False)  # บันทึก best k

    model = KMeans(n_clusters=best_k, n_init=10, random_state=42)  # สร้างโมเดลใหม่ด้วย best k
    pred = model.fit_predict(X)  # สอนและทำนายใหม่
    pd.DataFrame({"cluster": pred}).to_csv(
        os.path.join(RESULT_DIR, "kmeans_best_labels.csv"), index=False)  # บันทึกกลุ่มที่ได้จาก best k
    pd.Series(evaluate(X, y, pred), name="value").to_frame().to_csv(
        os.path.join(RESULT_DIR, "evaluation_best.csv"))  # บันทึกตัวชี้วัดของ best k


if __name__ == "__main__":  # รัน main() เมื่อสั่งรันไฟล์นี้โดยตรง
    main()
