# load_data.py
# หน้าที่ (ขั้นที่ 1): โหลดไฟล์ csv ข้อมูล EEG จากโฟลเดอร์ data/
# แล้วบันทึกสำเนาไว้ที่ results/raw.csv โดยเปลี่ยนชื่อคอลัมน์เฉลยเป็น "label"
# ตั้งค่าได้ด้วย environment variable:  EEG_CSV=path/ไฟล์.csv   LABEL_COL=ชื่อคอลัมน์

import glob  # ใช้ค้นหาไฟล์ตามรูปแบบชื่อ เช่น *.csv
import os  # ใช้จัดการ path และโฟลเดอร์
import sys  # ใช้หยุดโปรแกรมพร้อมข้อความ error

import pandas as pd  # ใช้อ่านและจัดการตารางข้อมูล

DATA_DIR = "data"  # โฟลเดอร์ที่เก็บข้อมูลดิบ
RESULT_DIR = "results"  # โฟลเดอร์ที่เก็บผลลัพธ์ระหว่างทาง


def find_csv():  # ฟังก์ชันหาไฟล์ csv ที่จะใช้
    path = os.environ.get("EEG_CSV")  # ดูว่าผู้ใช้ระบุ path ไฟล์มาเองหรือไม่
    if path:  # ถ้าระบุมา
        return path  # ใช้ไฟล์นั้นเลย
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))  # ไม่ระบุ -> หา csv ทั้งหมดใน data/
    if not files:  # ถ้าไม่เจอไฟล์เลย
        sys.exit("No .csv found in data/. Download the Kaggle EEG dataset and put it there.")  # หยุดและบอกวิธีแก้
    return files[0]  # ใช้ไฟล์แรกที่เจอ


def find_label_col(df):  # ฟังก์ชันหาคอลัมน์ที่เป็นเฉลย (label)
    col = os.environ.get("LABEL_COL")  # ดูว่าผู้ใช้ระบุชื่อคอลัมน์มาเองหรือไม่
    if col:  # ถ้าระบุมา
        if col not in df.columns:  # แต่ไม่มีคอลัมน์นี้ในไฟล์
            sys.exit(f"LABEL_COL '{col}' not in columns")  # หยุดและแจ้ง error
        return col  # ใช้คอลัมน์ที่ระบุ
    for name in ("label", "Label", "class", "Class", "target"):  # ลองเดาจากชื่อที่นิยมใช้
        if name in df.columns:  # ถ้ามีชื่อนี้
            return name  # ใช้ชื่อนั้น
    return df.columns[-1]  # เดาไม่ได้ -> ใช้คอลัมน์สุดท้ายเป็น label


def main():  # ฟังก์ชันหลักของไฟล์
    os.makedirs(RESULT_DIR, exist_ok=True)  # สร้างโฟลเดอร์ results/ ถ้ายังไม่มี
    path = find_csv()  # หาไฟล์ข้อมูล
    df = pd.read_csv(path)  # อ่านไฟล์เป็นตาราง
    label_col = find_label_col(df)  # หาคอลัมน์ label
    df = df.rename(columns={label_col: "label"})  # เปลี่ยนชื่อเป็น "label" ให้ไฟล์ถัดไปใช้ง่าย

    print("file       :", path)  # แสดงชื่อไฟล์ที่ใช้
    print("shape      :", df.shape)  # แสดงจำนวนแถว x คอลัมน์
    print("label col  :", label_col)  # แสดงชื่อคอลัมน์ label เดิม
    print("label count:\n", df["label"].value_counts())  # แสดงจำนวนข้อมูลในแต่ละคลาส

    df.to_csv(os.path.join(RESULT_DIR, "raw.csv"), index=False)  # บันทึกเป็น results/raw.csv


if __name__ == "__main__":  # รัน main() เมื่อสั่งรันไฟล์นี้โดยตรง
    main()
