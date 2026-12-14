# k_cluster_run.py
# หน้าที่: ไฟล์หลักสำหรับรันทั้งโปรเจกต์ตามลำดับ
# load_data -> preprocess -> k_mean -> evaluation -> tune_kmean -> plot_result

import subprocess  # ใช้สั่งรันไฟล์ python อื่นเป็น process แยก
import sys  # ใช้เรียก path ของ python ที่กำลังรันอยู่

steps = ["load_data.py", "preprocess.py", "k_mean.py", "evaluation.py", "tune_kmean.py", "plot_result.py"]  # รายชื่อไฟล์ที่ต้องรันตามลำดับ

for step in steps:  # วนรันทีละไฟล์
    print("\n==========", step, "==========")  # พิมพ์หัวข้อบอกว่ากำลังรันไฟล์ไหน
    subprocess.run([sys.executable, step], check=True)  # รันไฟล์ ถ้า error ให้หยุดทันที (check=True)

print("\nDone! See results/ (csv) and figures/ (png)")  # แจ้งว่าเสร็จ และบอกที่เก็บผลลัพธ์
