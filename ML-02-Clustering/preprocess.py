# preprocess.py
# หน้าที่ (ขั้นที่ 2): เตรียมข้อมูล -> ทำความสะอาด -> ปรับสเกล -> (ลดมิติด้วย PCA)
# label จะถูกแยกไว้ ใช้เพื่อประเมินผลเท่านั้น ไม่ได้ใช้ตอนเรียนรู้
# ผลลัพธ์: results/X_processed.csv (ฟีเจอร์), results/y.csv (label)

import os  # ใช้จัดการ path

import pandas as pd  # ใช้จัดการตาราง
from sklearn.decomposition import PCA  # ใช้ลดจำนวนมิติของข้อมูล
from sklearn.preprocessing import StandardScaler  # ใช้ปรับค่าให้เฉลี่ย 0 ส่วนเบี่ยงเบน 1

RESULT_DIR = "results"  # โฟลเดอร์ผลลัพธ์
USE_PCA = True  # True = ใช้ PCA ลดมิติ, False = ไม่ใช้
PCA_VARIANCE = 0.95  # เก็บ component ให้ครอบคลุมความแปรปรวน 95%


def main():  # ฟังก์ชันหลักของไฟล์
    df = pd.read_csv(os.path.join(RESULT_DIR, "raw.csv"))  # อ่านข้อมูลดิบจากขั้นที่ 1
    n0 = len(df)  # จำนวนแถวก่อนทำความสะอาด
    df = df.drop_duplicates().reset_index(drop=True)  # ลบแถวซ้ำ แล้วรีเซ็ตเลขแถว
    print("duplicates removed:", n0 - len(df))  # แสดงจำนวนแถวซ้ำที่ลบ

    y = df["label"].astype(str)  # แยกคอลัมน์ label ออกมา (แปลงเป็นข้อความ)
    X = df.drop(columns=["label"]).select_dtypes("number")  # ฟีเจอร์ = เฉพาะคอลัมน์ที่เป็นตัวเลข

    X = X.replace([float("inf"), float("-inf")], float("nan"))  # เปลี่ยนค่า infinity ให้เป็น NaN
    X = X.fillna(X.median())  # เติมค่าที่หายด้วยค่ากลาง (median) ของแต่ละคอลัมน์
    X = X.loc[:, X.std() > 0]  # ตัดคอลัมน์ที่ค่าคงที่ทิ้ง (ไม่มีข้อมูลให้แยกกลุ่ม)
    print("features kept:", X.shape[1])  # แสดงจำนวนฟีเจอร์ที่เหลือ

    X_scaled = StandardScaler().fit_transform(X)  # ปรับสเกลทุกฟีเจอร์ให้อยู่ในระดับเดียวกัน

    if USE_PCA:  # ถ้าเปิดใช้ PCA
        pca = PCA(n_components=PCA_VARIANCE, random_state=42)  # สร้าง PCA ที่เก็บความแปรปรวน 95%
        X_out = pca.fit_transform(X_scaled)  # แปลงข้อมูลเป็นมิติที่น้อยลง
        print(f"PCA: {X_scaled.shape[1]} -> {X_out.shape[1]} components "
              f"({PCA_VARIANCE:.0%} variance)")  # แสดงจำนวนมิติก่อน/หลัง
    else:  # ถ้าไม่ใช้ PCA
        X_out = X_scaled  # ใช้ข้อมูลที่ปรับสเกลแล้วเลย

    cols = [f"f{i}" for i in range(X_out.shape[1])]  # ตั้งชื่อคอลัมน์ f0, f1, f2, ...
    pd.DataFrame(X_out, columns=cols).to_csv(os.path.join(RESULT_DIR, "X_processed.csv"), index=False)  # บันทึกฟีเจอร์
    y.to_frame("label").to_csv(os.path.join(RESULT_DIR, "y.csv"), index=False)  # บันทึก label


if __name__ == "__main__":  # รัน main() เมื่อสั่งรันไฟล์นี้โดยตรง
    main()
