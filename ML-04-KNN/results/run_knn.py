"""Classify hourly household electricity use with a leakage-aware KNN workflow."""
# คำอธิบาย: ข้อความนี้สรุปหน้าที่ของไฟล์ว่าใช้โมเดล KNN จำแนกระดับการใช้ไฟฟ้ารายชั่วโมง
# โดยออกแบบขั้นตอนแบ่งข้อมูลเพื่อป้องกันข้อมูลอนาคตรั่วไหลไปใช้ตอนฝึกโมเดล

from __future__ import annotations  # ช่วยให้สามารถอ้างอิงชนิดข้อมูลบางแบบได้สะดวกขึ้น

import argparse  # ใช้รับค่าหรือพารามิเตอร์จากคำสั่งตอนเรียกโปรแกรม
import zipfile  # ใช้เปิดและแตกไฟล์ ZIP ที่เก็บชุดข้อมูล
from pathlib import Path  # ใช้จัดการตำแหน่งโฟลเดอร์และชื่อไฟล์

import matplotlib  # ไลบรารีสำหรับสร้างกราฟ
matplotlib.use("Agg")  # เลือก backend ที่สร้างไฟล์ภาพได้โดยไม่ต้องเปิดหน้าต่างกราฟ
import matplotlib.pyplot as plt  # ใช้สร้างและบันทึกกราฟ
import numpy as np  # ใช้คำนวณตัวเลขและฟังก์ชันทางคณิตศาสตร์
import pandas as pd  # ใช้อ่าน จัดการ และวิเคราะห์ข้อมูลในรูปแบบตาราง
from sklearn.impute import SimpleImputer  # ใช้เติมค่าข้อมูลที่หายไป
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,  # เครื่องมือประเมินผลและแสดง Confusion Matrix
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier  # เรียกใช้โมเดล K-Nearest Neighbors (KNN)
from sklearn.pipeline import make_pipeline  # รวมขั้นตอนเตรียมข้อมูลและโมเดลให้ทำงานต่อเนื่องกัน
from sklearn.preprocessing import StandardScaler  # ปรับสเกลข้อมูลให้อยู่ในช่วงที่เหมาะสม

# กำหนดตำแหน่งโฟลเดอร์หลัก โดยอ้างอิงจากตำแหน่งของไฟล์ Python นี้
ROOT = Path(__file__).resolve().parent  # โฟลเดอร์ที่เก็บไฟล์ run_knn.py
DATA_DIR = ROOT / "data"  # โฟลเดอร์สำหรับเก็บชุดข้อมูลต้นฉบับ
RESULTS_DIR = ROOT / "results"  # โฟลเดอร์สำหรับเก็บตารางผลการประเมิน
PREDICTIONS_DIR = ROOT / "_result"  # โฟลเดอร์สำหรับเก็บผลทำนายของชุดทดสอบ
FIGURES_DIR = ROOT / "figures"  # โฟลเดอร์สำหรับเก็บรูปกราฟที่โปรแกรมสร้าง
DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/uciml/electric-power-consumption-data-set"  # ที่อยู่สำหรับดาวน์โหลดชุดข้อมูล
LABELS = ["Low", "Medium", "High"]  # ชื่อกลุ่มระดับการใช้ไฟฟ้า 3 ระดับ
FEATURES = [  # รายชื่อตัวแปรที่นำเข้าโมเดลเพื่อใช้จำแนกข้อมูล
    "Global_reactive_power", "Voltage", "Sub_metering_1",
    "Sub_metering_2", "Sub_metering_3", "hour_sin", "hour_cos",
    "weekday_sin", "weekday_cos",
]
K_CANDIDATES = [5, 11, 21, 31]  # จำนวนเพื่อนบ้าน K ที่จะทดลองเพื่อหาโมเดลที่เหมาะสม


def get_data_file() -> Path:
    """Find the Kaggle TXT file; extract a local ZIP or download it on demand."""
    # ฟังก์ชันนี้ค้นหาไฟล์ข้อมูล TXT ถ้าไม่พบจะลองแตก ZIP หรือดาวน์โหลดชุดข้อมูล
    DATA_DIR.mkdir(exist_ok=True)  # สร้างโฟลเดอร์ data หากยังไม่มี โดยไม่แจ้งข้อผิดพลาดถ้ามีอยู่แล้ว
    txt_files = sorted(DATA_DIR.glob("*.txt"))  # ค้นหาไฟล์นามสกุล .txt ภายในโฟลเดอร์ data
    if txt_files:  # ตรวจสอบว่าพบไฟล์ TXT หรือไม่
        return txt_files[0]  # ถ้าพบ ให้เลือกไฟล์ TXT ไฟล์แรกมาใช้งาน
    zip_files = sorted(DATA_DIR.glob("*.zip"))  # ค้นหาไฟล์ ZIP ภายในโฟลเดอร์ data
    if not zip_files:  # ถ้าไม่พบทั้งไฟล์ TXT และ ZIP ให้ดาวน์โหลดชุดข้อมูล
        try:  # เริ่มส่วนที่อาจเกิดข้อผิดพลาดระหว่างดาวน์โหลด
            from urllib.request import urlopen  # ใช้เชื่อมต่อ URL เพื่อดาวน์โหลดข้อมูล

            archive = DATA_DIR / "electric-power-consumption.zip"  # กำหนดชื่อไฟล์ ZIP ที่จะบันทึก
            with urlopen(DATA_URL, timeout=60) as response, archive.open("wb") as out:  # เปิดการเชื่อมต่อและเปิดไฟล์สำหรับเขียนข้อมูล
                out.write(response.read())  # อ่านข้อมูลจากเว็บไซต์แล้วเขียนลงไฟล์ ZIP
            zip_files = [archive]  # เก็บตำแหน่ง ZIP ที่ดาวน์โหลดไว้ในรายการไฟล์
        except Exception as exc:  # หากดาวน์โหลดไม่สำเร็จ ให้จัดการข้อผิดพลาด
            raise RuntimeError(  # แจ้งผู้ใช้ว่าต้องดาวน์โหลดชุดข้อมูลด้วยตนเอง
                "Could not download the public Kaggle file. Download the dataset ZIP "
                "manually and place it in the data/ folder."
            ) from exc
    with zipfile.ZipFile(zip_files[0]) as archive:  # เปิดไฟล์ ZIP ที่พบหรือดาวน์โหลดมา
        matches = [n for n in archive.namelist() if n.lower().endswith(".txt")]  # เลือกชื่อไฟล์ TXT ที่อยู่ใน ZIP
        if not matches:  # ตรวจสอบว่าใน ZIP มีไฟล์ TXT หรือไม่
            raise ValueError("The dataset ZIP does not contain the expected TXT file.")  # แจ้งข้อผิดพลาดถ้าไม่มีไฟล์ TXT
        archive.extract(matches[0], DATA_DIR)  # แตกไฟล์ TXT ที่เลือกไปไว้ในโฟลเดอร์ data
        return DATA_DIR / matches[0]  # ส่งคืนตำแหน่งไฟล์ TXT ที่แตกออกมาแล้ว


def prepare_hourly(path: Path) -> pd.DataFrame:
    """Parse minute data, aggregate complete-enough hours, and create time features."""
    # ฟังก์ชันนี้อ่านข้อมูลรายนาที ทำความสะอาด รวมเป็นข้อมูลรายชั่วโมง และสร้างตัวแปรเวลา
    raw = pd.read_csv(path, sep=";", na_values=["?", ""], low_memory=False)  # อ่าน CSV ที่คั่นคอลัมน์ด้วย ; และกำหนด ? หรือช่องว่างเป็นค่าว่าง
    stamp = pd.to_datetime(raw["Date"] + " " + raw["Time"],  # รวมวันที่กับเวลาให้เป็นข้อมูลวันและเวลารูปแบบ datetime
                           format="%d/%m/%Y %H:%M:%S", errors="coerce")  # ระบุรูปแบบวันที่ และเปลี่ยนค่าที่อ่านไม่ได้เป็น NaT
    values = raw.drop(columns=["Date", "Time"]).apply(pd.to_numeric, errors="coerce")  # ตัดคอลัมน์วันเวลาออกและแปลงคอลัมน์ที่เหลือเป็นตัวเลข
    values.index = stamp  # ใช้วันและเวลาเป็นดัชนีของตารางข้อมูล
    values = values.loc[values.index.notna()].sort_index()  # ลบแถวที่เวลาไม่ถูกต้อง แล้วเรียงข้อมูลตามเวลา
    values = values.loc[~values.index.duplicated(keep="first")]  # ลบรายการเวลาซ้ำ โดยเก็บรายการแรกไว้

    hourly = values.resample("h").mean()  # รวมข้อมูลรายนาทีให้เป็นค่าเฉลี่ยของแต่ละชั่วโมง
    valid = values["Global_active_power"].resample("h").count()  # นับจำนวนข้อมูลการใช้ไฟฟ้าที่ไม่ว่างในแต่ละชั่วโมง
    hourly = hourly.loc[valid >= 45].copy()  # เก็บเฉพาะชั่วโมงที่มีข้อมูลอย่างน้อย 45 นาที
    hourly["valid_minutes"] = valid.loc[hourly.index]  # เพิ่มคอลัมน์แสดงจำนวนข้อมูลนาทีที่ใช้ได้ในแต่ละชั่วโมง
    hour = hourly.index.hour  # ดึงเลขชั่วโมงจากวันและเวลาของแต่ละแถว
    weekday = hourly.index.dayofweek  # ดึงวันในสัปดาห์ โดยวันจันทร์มีค่า 0
    hourly["hour_sin"] = np.sin(2 * np.pi * hour / 24)  # แปลงชั่วโมงเป็นค่า sin เพื่อแทนตำแหน่งเวลาแบบวนรอบ
    hourly["hour_cos"] = np.cos(2 * np.pi * hour / 24)  # แปลงชั่วโมงเป็นค่า cos เพื่อช่วยให้โมเดลเข้าใจเวลาที่ต่อเนื่องกัน
    hourly["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)  # แปลงวันในสัปดาห์เป็นค่า sin แบบวนรอบ 7 วัน
    hourly["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)  # แปลงวันในสัปดาห์เป็นค่า cos แบบวนรอบ 7 วัน
    hourly.index.name = "timestamp"  # ตั้งชื่อดัชนีเวลาให้เข้าใจง่าย
    return hourly  # ส่งคืนตารางข้อมูลที่เตรียมพร้อมแล้ว


def chronological_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split older records for training and newer records for validation and test."""
    # ฟังก์ชันนี้แบ่งข้อมูลตามลำดับเวลา เพื่อให้ข้อมูลเก่ากว่าใช้ฝึกและข้อมูลใหม่กว่าใช้ทดสอบ
    first = int(len(data) * 0.60)  # คำนวณตำแหน่งแบ่งข้อมูล 60 เปอร์เซ็นต์แรกเป็นชุดฝึก
    second = int(len(data) * 0.80)  # คำนวณตำแหน่ง 80 เปอร์เซ็นต์ เพื่อแบ่งชุดตรวจสอบอีก 20 เปอร์เซ็นต์
    return data.iloc[:first].copy(), data.iloc[first:second].copy(), data.iloc[second:].copy()  # คืนค่า train 60%, validation 20% และ test 20%


def make_labels(power: pd.Series, cuts: list[float]) -> pd.Series:
    # ฟังก์ชันนี้แปลงค่าการใช้ไฟฟ้าต่อชั่วโมงให้เป็นป้ายกำกับ Low, Medium หรือ High
    return pd.cut(power, [-np.inf, *cuts, np.inf], labels=LABELS,  # แบ่งค่าการใช้ไฟฟ้าตามจุดตัดที่กำหนดและตั้งชื่อแต่ละกลุ่ม
                  right=False).astype("string")  # กำหนดช่วงแบบไม่รวมขอบขวา และแปลงผลเป็นชนิดข้อความ


def fit_and_evaluate(hourly: pd.DataFrame) -> dict[str, object]:
    # ฟังก์ชันหลักสำหรับแบ่งข้อมูล ฝึกโมเดล เลือกค่า K ประเมินผล และบันทึกผลลัพธ์
    train, validation, test = chronological_split(hourly)  # แบ่งข้อมูลเป็นชุดฝึก ชุดตรวจสอบ และชุดทดสอบตามเวลา
    # คำนวณจุดแบ่งระดับการใช้ไฟจากชุดฝึกเท่านั้น เพื่อป้องกันข้อมูลอนาคตมีผลต่อการกำหนดกลุ่ม
    cuts = train["Global_active_power"].quantile([1 / 3, 2 / 3]).tolist()  # หาค่าควอนไทล์ 1/3 และ 2/3 เพื่อใช้แบ่งเป็น 3 ระดับ
    y_train = make_labels(train["Global_active_power"], cuts)  # สร้างป้ายกำกับระดับการใช้ไฟฟ้าสำหรับชุดฝึก
    y_validation = make_labels(validation["Global_active_power"], cuts)  # ใช้จุดแบ่งเดิมสร้างป้ายกำกับของชุดตรวจสอบ
    y_test = make_labels(test["Global_active_power"], cuts)  # ใช้จุดแบ่งเดิมสร้างป้ายกำกับของชุดทดสอบ

    tuning_rows: list[dict[str, float | int]] = []  # สร้างรายการว่างสำหรับเก็บคะแนนของค่า K แต่ละค่า
    for k in K_CANDIDATES:  # ทดลองจำนวนเพื่อนบ้านตามรายการ K_CANDIDATES ทีละค่า
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),  # สร้างขั้นตอนเติมค่าว่างด้วยมัธยฐาน แล้วปรับมาตรฐานข้อมูล
                              KNeighborsClassifier(n_neighbors=k, weights="distance",  # สร้างโมเดล KNN โดยใช้จำนวนเพื่อนบ้าน k และให้น้ำหนักตามระยะทาง
                                                   metric="minkowski", p=2, n_jobs=1))  # ใช้ระยะ Minkowski เมื่อ p=2 ซึ่งเทียบเท่าระยะ Euclidean
        model.fit(train[FEATURES], y_train)  # ฝึกขั้นตอนเตรียมข้อมูลและโมเดลด้วยชุดฝึก
        prediction = model.predict(validation[FEATURES])  # ให้โมเดลทำนายกลุ่มของข้อมูลชุดตรวจสอบ
        tuning_rows.append({"k": k, "validation_accuracy": accuracy_score(y_validation, prediction),  # เก็บค่า K และความถูกต้องของการทำนาย
                            "validation_macro_f1": f1_score(y_validation, prediction,  # คำนวณ Macro-F1 โดยเฉลี่ยคะแนน F1 ของแต่ละกลุ่ม
                                                            labels=LABELS, average="macro",
                                                            zero_division=0)})
    tuning = pd.DataFrame(tuning_rows)  # แปลงคะแนนของ K ทุกค่าให้เป็นตาราง
    # หาก Macro-F1 เท่ากัน จะเลือกค่า K ที่เล็กกว่าเพื่อให้การเลือกผลลัพธ์แน่นอน
    best_k = int(tuning.sort_values(["validation_macro_f1", "k"],  # เรียงคะแนน Macro-F1 จากมากไปน้อย และเรียง K จากน้อยไปมาก
                                    ascending=[False, True]).iloc[0]["k"])  # เลือกค่า K แถวแรกเป็นค่า K ที่ดีที่สุด
    final_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),  # สร้าง Pipeline สำหรับโมเดลสุดท้าย โดยเติมค่าว่างและปรับสเกลก่อน
                                KNeighborsClassifier(n_neighbors=best_k, weights="distance",  # ใช้ค่า K ที่ดีที่สุดจากการตรวจสอบ
                                                     metric="minkowski", p=2, n_jobs=1))  # กำหนดวิธีคำนวณระยะทางแบบ Euclidean
    final_model.fit(train[FEATURES], y_train)  # ฝึกโมเดลสุดท้ายด้วยชุดฝึก
    prediction = final_model.predict(test[FEATURES])  # ใช้โมเดลทำนายข้อมูลชุดทดสอบที่ยังไม่ใช้เลือกค่า K

    RESULTS_DIR.mkdir(exist_ok=True)  # สร้างโฟลเดอร์ results หากยังไม่มี
    PREDICTIONS_DIR.mkdir(exist_ok=True)  # สร้างโฟลเดอร์ _result หากยังไม่มี
    FIGURES_DIR.mkdir(exist_ok=True)  # สร้างโฟลเดอร์ figures หากยังไม่มี
    tuning.to_csv(RESULTS_DIR / "k_validation_scores.csv", index=False)  # บันทึกคะแนนของค่า K แต่ละค่าเป็นไฟล์ CSV
    pd.DataFrame({"actual": y_test, "predicted": prediction}, index=test.index).to_csv(  # สร้างตารางเปรียบเทียบค่าจริงกับค่าที่โมเดลทำนาย
        PREDICTIONS_DIR / "test_predictions.csv")  # บันทึกผลการทำนายชุดทดสอบเป็น CSV
    pd.DataFrame(classification_report(y_test, prediction, labels=LABELS,  # สร้างรายงาน precision, recall, F1-score ของแต่ละกลุ่ม
                                       output_dict=True, zero_division=0)).T.to_csv(  # แปลงรายงานเป็นตารางและสลับแถวกับคอลัมน์
        RESULTS_DIR / "classification_report.csv")  # บันทึกรายงานผลการจำแนกเป็น CSV
    matrix = confusion_matrix(y_test, prediction, labels=LABELS)  # คำนวณ Confusion Matrix เพื่อดูจำนวนทำนายถูกและผิดของแต่ละกลุ่ม
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).rename_axis("actual").to_csv(  # สร้างตาราง Confusion Matrix พร้อมชื่อแถวและคอลัมน์
        RESULTS_DIR / "confusion_matrix.csv")  # บันทึก Confusion Matrix เป็น CSV
    summary = pd.DataFrame([{  # สร้างตารางสรุปค่าหลักของการทดลอง
        "best_k": best_k, "train_hours": len(train), "validation_hours": len(validation),  # เก็บค่า K ที่เลือกและจำนวนชั่วโมงของชุดข้อมูลแต่ละส่วน
        "test_hours": len(test), "low_medium_cut_kw": cuts[0], "medium_high_cut_kw": cuts[1],  # เก็บจำนวนชั่วโมงทดสอบและค่าจุดแบ่งระดับการใช้ไฟฟ้า
        "test_accuracy": accuracy_score(y_test, prediction),  # คำนวณสัดส่วนการทำนายถูกทั้งหมดบนชุดทดสอบ
        "test_macro_precision": precision_score(y_test, prediction, labels=LABELS,  # คำนวณค่า Precision เฉลี่ยของทั้ง 3 กลุ่ม
                                                 average="macro", zero_division=0),
        "test_macro_recall": recall_score(y_test, prediction, labels=LABELS,  # คำนวณค่า Recall เฉลี่ยของทั้ง 3 กลุ่ม
                                           average="macro", zero_division=0),
        "test_macro_f1": f1_score(y_test, prediction, labels=LABELS,  # คำนวณค่า Macro-F1 เฉลี่ยของทั้ง 3 กลุ่ม
                                  average="macro", zero_division=0),
    }])
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)  # บันทึกตารางสรุปผลการทดลองเป็น CSV
    draw_figures(hourly, tuning, y_test, prediction, matrix)  # เรียกฟังก์ชันวาดกราฟและบันทึกภาพประกอบผลการทดลอง
    return {"summary": summary.iloc[0].to_dict(), "tuning": tuning}  # ส่งคืนผลสรุปหนึ่งแถวและตารางคะแนนการเลือกค่า K


def draw_figures(hourly: pd.DataFrame, tuning: pd.DataFrame, y_test: pd.Series,
                 prediction: np.ndarray, matrix: np.ndarray) -> None:
    # ฟังก์ชันนี้สร้างกราฟข้อมูลการใช้ไฟฟ้า กราฟเลือกค่า K และกราฟ Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))  # สร้างพื้นที่กราฟ 1 แถว 2 ช่อง
    daily = hourly["Global_active_power"].resample("D").mean()  # รวมค่าการใช้ไฟฟ้าเป็นค่าเฉลี่ยรายวัน
    axes[0].plot(daily.index, daily, color="#2878b5", linewidth=0.7)  # วาดกราฟแนวโน้มการใช้ไฟฟ้าเฉลี่ยรายวัน
    axes[0].set(title="Daily mean household active power", ylabel="Power (kW)")  # ตั้งชื่อกราฟและชื่อแกนตั้ง
    axes[0].grid(alpha=0.2)  # เปิดเส้นตารางแบบจางเพื่อช่วยอ่านค่า
    axes[1].plot(tuning["k"], tuning["validation_macro_f1"], marker="o", color="#e07a27")  # วาดกราฟเปรียบเทียบค่า K กับคะแนน Macro-F1
    axes[1].set(title="Choose K using validation macro-F1", xlabel="K neighbors",  # ตั้งชื่อกราฟและชื่อแกนนอน
                ylabel="Macro-F1", xticks=tuning["k"], ylim=(0, 1))  # ตั้งชื่อแกนตั้ง ตำแหน่งค่า K และช่วงคะแนน 0 ถึง 1
    axes[1].grid(alpha=0.2)  # เปิดเส้นตารางของกราฟเลือกค่า K
    fig.tight_layout()  # จัดระยะห่างของกราฟไม่ให้ข้อความทับกัน
    fig.savefig(FIGURES_DIR / "data_and_k_selection.png", dpi=160)  # บันทึกกราฟข้อมูลและการเลือกค่า K เป็นไฟล์ภาพ
    plt.close(fig)  # ปิดรูปเพื่อคืนหน่วยความจำ

    fig, ax = plt.subplots(figsize=(6, 5))  # สร้างพื้นที่สำหรับกราฟ Confusion Matrix
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(  # แสดง Confusion Matrix พร้อมชื่อกลุ่ม Low, Medium และ High
        ax=ax, cmap="Blues", colorbar=False, values_format="d")  # ใช้โทนสีน้ำเงิน ปิดแถบสี และแสดงจำนวนเป็นเลขจำนวนเต็ม
    ax.set_title("KNN test confusion matrix")  # ตั้งชื่อกราฟ Confusion Matrix
    fig.tight_layout()  # จัดองค์ประกอบภายในรูปให้พอดี
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=160)  # บันทึกกราฟ Confusion Matrix เป็นไฟล์ภาพ
    plt.close(fig)  # ปิดรูปหลังบันทึกเสร็จ

    fig, ax = plt.subplots(figsize=(12, 2.8))  # สร้างพื้นที่สำหรับแผนภาพลำดับขั้นตอนการทำงาน
    ax.axis("off")  # ซ่อนแกนเพื่อให้เหลือเฉพาะแผนภาพ
    steps = ["Minute data\n+ timestamps", "Clean & aggregate\nhourly means", "Create 3 labels\nfrom train terciles",  # กำหนดข้อความแต่ละขั้นตอนของกระบวนการ
             "Chronological\n60 / 20 / 20 split", "Impute + scale\n(train fit only)",
             "Tune K\n(validation macro-F1)", "Final test\n(metrics + matrix)"]
    xs = np.linspace(0.07, 0.93, len(steps))  # กระจายตำแหน่งของกล่องแต่ละขั้นตอนให้ห่างเท่า ๆ กัน
    for i, (x, label) in enumerate(zip(xs, steps)):  # วนสร้างกล่องข้อความตามลำดับขั้นตอน
        ax.text(x, 0.5, label, ha="center", va="center", fontsize=9,  # วางข้อความไว้กลางกล่อง
                bbox={"boxstyle": "round,pad=0.5", "facecolor": "#eef5fb",  # กำหนดกล่องมุมโค้งและสีพื้นหลัง
                      "edgecolor": "#3778a8"}, transform=ax.transAxes)  # กำหนดสีเส้นขอบและใช้พิกัดของพื้นที่กราฟ
        if i < len(steps) - 1:  # วาดลูกศรเฉพาะเมื่อยังไม่ใช่ขั้นตอนสุดท้าย
            ax.annotate("", xy=(xs[i + 1] - 0.055, 0.5), xytext=(x + 0.055, 0.5),  # กำหนดจุดเริ่มต้นและจุดสิ้นสุดของลูกศร
                        xycoords=ax.transAxes, arrowprops={"arrowstyle": "->", "color": "#555"})  # วาดลูกศรเชื่อมขั้นตอนถัดไป
    fig.tight_layout()  # จัดวางแผนภาพให้พอดีกับพื้นที่
    fig.savefig(FIGURES_DIR / "workflow.png", dpi=180, bbox_inches="tight")  # บันทึกแผนภาพขั้นตอนการทำงานเป็นไฟล์ภาพ
    plt.close(fig)  # ปิดรูปหลังบันทึกเสร็จ


def main() -> None:
    # ฟังก์ชันเริ่มต้นโปรแกรม รับตำแหน่งชุดข้อมูลและเรียกขั้นตอนประมวลผลทั้งหมด
    parser = argparse.ArgumentParser(description=__doc__)  # สร้างตัวจัดการคำสั่ง พร้อมใช้คำอธิบายด้านบนเป็นรายละเอียดโปรแกรม
    parser.add_argument("--data", type=Path, help="TXT or ZIP dataset path (optional)")  # เพิ่มตัวเลือก --data เพื่อระบุไฟล์ TXT หรือ ZIP ด้วยตนเอง
    args = parser.parse_args()  # อ่านค่าคำสั่งที่ผู้ใช้ป้อนตอนเรียกโปรแกรม
    file_path = args.data or get_data_file()  # ใช้ไฟล์ที่ผู้ใช้ระบุ หรือค้นหา/ดาวน์โหลดไฟล์ให้อัตโนมัติ
    if file_path.suffix.lower() == ".zip":  # ตรวจสอบว่าไฟล์ที่ได้รับเป็น ZIP หรือไม่
        with zipfile.ZipFile(file_path) as archive:  # เปิดไฟล์ ZIP เพื่อค้นหาชุดข้อมูลด้านใน
            name = next((n for n in archive.namelist() if n.lower().endswith(".txt")), None)  # หาไฟล์ TXT ไฟล์แรกใน ZIP ถ้าไม่พบให้ได้ค่า None
            if name is None:  # ตรวจสอบว่าไม่พบไฟล์ TXT หรือไม่
                raise ValueError("The ZIP file contains no TXT dataset.")  # แจ้งข้อผิดพลาดหาก ZIP ไม่มีชุดข้อมูล TXT
            extracted = DATA_DIR / Path(name).name  # กำหนดตำแหน่งปลายทางโดยใช้ชื่อไฟล์ TXT
            extracted.parent.mkdir(exist_ok=True)  # สร้างโฟลเดอร์ปลายทางหากยังไม่มี
            extracted.write_bytes(archive.read(name))  # อ่านข้อมูลจาก ZIP แล้วเขียนเป็นไฟล์ TXT
            file_path = extracted  # เปลี่ยนตำแหน่งไฟล์ที่ใช้ประมวลผลให้เป็นไฟล์ TXT ที่แตกแล้ว
    hourly = prepare_hourly(file_path)  # อ่านและเตรียมข้อมูลให้เป็นข้อมูลรายชั่วโมง
    result = fit_and_evaluate(hourly)  # ฝึกโมเดล KNN ประเมินผล และรับผลสรุปกลับมา
    print("Experiment completed")  # แสดงข้อความเมื่อการทดลองทำงานเสร็จ
    print(pd.Series(result["summary"]).to_string())  # แสดงค่าผลสรุปของโมเดลในหน้าจอ Terminal
    print(f"Outputs: {RESULTS_DIR}, {PREDICTIONS_DIR}, and {FIGURES_DIR}")  # แสดงตำแหน่งโฟลเดอร์ที่เก็บไฟล์ผลลัพธ์


if __name__ == "__main__":  # ตรวจสอบว่าไฟล์นี้ถูกรันโดยตรง ไม่ใช่ถูกเรียกนำเข้าเป็นโมดูล
    main()  # เรียกฟังก์ชัน main เพื่อเริ่มการทำงานของโปรแกรม
