# evaluation.py : ตรวจว่ากลุ่มที่ K-Means ให้มา "ดีแค่ไหน" (รัน k_cluster_run.py ก่อน)
import numpy as np, pandas as pd  # numpy ใช้สุ่ม, pandas ใช้อ่าน/เขียน csv
from sklearn.cluster import KMeans  # ใช้รันซ้ำเพื่อทดสอบความนิ่ง (ชุด B)
from sklearn.preprocessing import StandardScaler  # ปรับสเกลให้เหมือนตอนจัดกลุ่ม
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, normalized_mutual_info_score)  # ตัวชี้วัดทั้งหมด

RES_A, RES_B = "results/eeg_dataset", "results/features_raw"  # โฟลเดอร์ผลของชุด A และ B
FEAT_A = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]  # ฟีเจอร์ที่ใช้จัดกลุ่มชุด A
LABELS = ["stress", "valence", "arousal"]  # เฉลยชุด A (ใช้ตรวจผลเท่านั้น ไม่ได้ใช้จัดกลุ่ม)


def internal(X, c):  # ตัวชี้วัดภายใน: ดูรูปร่างของกลุ่ม ไม่ต้องมีเฉลย
    return {"silhouette": silhouette_score(X, c),  # ยิ่งสูงยิ่งดี (-1 ถึง 1)
            "davies_bouldin": davies_bouldin_score(X, c),  # ยิ่งต่ำยิ่งดี
            "calinski_harabasz": calinski_harabasz_score(X, c)}  # ยิ่งสูงยิ่งดี


def purity(y, c):  # สัดส่วนที่ถูก ถ้าให้แต่ละกลุ่มตอบด้วยป้ายที่พบมากสุด
    t = pd.crosstab(c, y)  # ตารางนับ กลุ่ม x เฉลย
    return t.max(axis=1).sum() / t.values.sum()  # ผลรวมค่ามากสุดของแต่ละกลุ่ม / จำนวนทั้งหมด


def evaluate_a():  # ชุด A: มีเฉลย จึงเทียบกลุ่มกับเฉลยได้
    df = pd.read_csv(f"{RES_A}/cluster_result.csv")  # ข้อมูล + กลุ่มที่ K-Means ให้
    X = StandardScaler().fit_transform(df[FEAT_A])  # สเกลแบบเดียวกับตอนจัดกลุ่ม
    rng, rows = np.random.default_rng(42), []  # rng สำหรับสร้างกลุ่มสุ่ม, rows เก็บผล
    for k in (2, 3, 4):  # ทุกจำนวนกลุ่มที่เคยลอง
        c = df[f"cluster_k{k}"]  # กลุ่มที่ได้เมื่อใช้ k นี้
        for y in LABELS:  # เทียบกับเฉลยทีละอย่าง
            rows.append({"k": k, "target": y, **internal(X, c),  # ตัวชี้วัดภายใน
                "ARI": adjusted_rand_score(df[y], c),  # 0 = เท่าสุ่ม, 1 = ตรงเป๊ะ
                "NMI": normalized_mutual_info_score(df[y], c),  # ข้อมูลร่วมระหว่างกลุ่มกับเฉลย
                "purity": purity(df[y], c),  # สัดส่วนที่ถูก
                "majority_share": df[y].value_counts(normalize=True).max(),  # ค่าของการเดา (ป้ายที่พบมากสุด)
                "ARI_random": adjusted_rand_score(df[y], rng.integers(0, k, len(df)))})  # ARI ของกลุ่มสุ่ม
    pd.DataFrame(rows).round(4).to_csv(f"{RES_A}/evaluation.csv", index=False)  # บันทึกตารางผล
    for k in (2, 3):  # ตาราง crosstab ที่ k = 2 และ 3
        parts = [pd.crosstab(df[f"cluster_k{k}"], df[y]).add_prefix("label_")  # นับป้ายเฉลยในแต่ละกลุ่ม
                 .rename_axis("cluster").assign(target=y).reset_index() for y in LABELS]  # ใส่ชื่อ target
        pd.concat(parts).to_csv(f"{RES_A}/crosstab_k{k}.csv", index=False)  # รวมทุกเฉลยไว้ไฟล์เดียว


def evaluate_b():  # ชุด B: ไม่มีเฉลย ใช้ได้เฉพาะตัวชี้วัดภายใน + ทดสอบความนิ่ง
    f = pd.read_csv(f"{RES_B}/eeg_features.csv")  # ฟีเจอร์ของแต่ละช่วงเวลา
    r = pd.read_csv(f"{RES_B}/cluster_result.csv")  # กลุ่มที่ K-Means ให้
    X = StandardScaler().fit_transform(f.drop(columns="start_s"))  # สเกลฟีเจอร์ (ตัดคอลัมน์เวลาออก)
    rows = []  # เก็บผลของแต่ละ k
    for k in (2, 3):  # จำนวนกลุ่มที่ลองกับชุด B
        c = r[f"cluster_k{k}"]  # กลุ่มที่ได้เมื่อใช้ k นี้
        again = [KMeans(k, n_init=10, random_state=s).fit_predict(X) for s in (1, 2, 3, 4)]  # รันใหม่ด้วย seed อื่น
        rows.append({"k": k, **internal(X, c),  # ตัวชี้วัดภายใน
                     "seed_stability_ARI": np.mean([adjusted_rand_score(c, a) for a in again]),  # 1 = ผลไม่ขึ้นกับ seed
                     "cluster_sizes": "/".join(map(str, np.bincount(c)))})  # จำนวนช่วงเวลาในแต่ละกลุ่ม
    pd.DataFrame(rows).round(4).to_csv(f"{RES_B}/evaluation.csv", index=False)  # บันทึกตารางผล


if __name__ == "__main__":  # ทำงานเมื่อสั่งรันไฟล์นี้โดยตรง
    evaluate_a(); evaluate_b()  # ประเมินทั้งสองชุดข้อมูล
    for d in (RES_A, RES_B):  # พิมพ์ผลให้ดูบนหน้าจอ
        print(pd.read_csv(f"{d}/evaluation.csv").to_string(index=False), "\n")
