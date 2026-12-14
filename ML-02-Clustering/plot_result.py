# plot_result.py
# หน้าที่ (ขั้นที่ 6): สร้างกราฟบันทึกไว้ในโฟลเดอร์ figures/
#  1) กราฟ elbow + silhouette เทียบกับ k
#  2) scatter plot ของข้อมูลหลังลดเหลือ 2 มิติ (เทียบกลุ่มที่ได้ กับ label จริง)
#  3) heatmap เทียบ label จริงกับกลุ่มที่โมเดลแบ่ง

import os  # ใช้จัดการ path และโฟลเดอร์

import matplotlib  # ไลบรารีวาดกราฟ
matplotlib.use("Agg")  # ตั้งให้วาดลงไฟล์ได้เลยโดยไม่ต้องเปิดหน้าต่าง
import matplotlib.pyplot as plt  # ตัวช่วยวาดกราฟ
import pandas as pd  # ใช้จัดการตาราง
from sklearn.decomposition import PCA  # ใช้ลดเหลือ 2 มิติเพื่อวาดกราฟ

RESULT_DIR = "results"  # โฟลเดอร์ผลลัพธ์ (อ่านเข้า)
FIG_DIR = "figures"  # โฟลเดอร์เก็บรูปกราฟ (เขียนออก)


def plot_tuning():  # วาดกราฟ elbow และ silhouette
    t = pd.read_csv(os.path.join(RESULT_DIR, "tune_kmean.csv"))  # อ่านผลการจูนค่า k
    best_k = int(pd.read_csv(os.path.join(RESULT_DIR, "best_k.csv"))["best_k"][0])  # อ่านค่า k ที่ดีที่สุด
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))  # สร้างรูปที่มี 2 กราฟเคียงกัน
    ax[0].plot(t["k"], t["inertia"], "o-")  # กราฟซ้าย: inertia ตาม k
    ax[0].set(title="Elbow method", xlabel="k", ylabel="Inertia")  # ตั้งชื่อกราฟและแกน
    ax[1].plot(t["k"], t["silhouette"], "o-", color="tab:orange")  # กราฟขวา: silhouette ตาม k
    ax[1].axvline(best_k, ls="--", color="gray", label=f"best k = {best_k}")  # ขีดเส้นประตรง k ที่ดีที่สุด
    ax[1].set(title="Silhouette score", xlabel="k", ylabel="Silhouette")  # ตั้งชื่อกราฟและแกน
    ax[1].legend()  # แสดงคำอธิบายเส้นประ
    fig.tight_layout()  # จัดระยะไม่ให้ซ้อนกัน
    fig.savefig(os.path.join(FIG_DIR, "tuning.png"), dpi=150)  # บันทึกเป็นไฟล์รูป
    plt.close(fig)  # ปิดรูปเพื่อคืนหน่วยความจำ


def plot_scatter(X, y, pred):  # วาด scatter plot 2 มิติ
    xy = PCA(n_components=2, random_state=42).fit_transform(X)  # ลดข้อมูลเหลือ 2 มิติ (PC1, PC2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))  # สร้างรูปที่มี 2 กราฟเคียงกัน
    ax[0].scatter(xy[:, 0], xy[:, 1], c=pred, cmap="tab10", s=8)  # กราฟซ้าย: สีตามกลุ่มที่ K-Means แบ่ง
    ax[0].set(title="K-Means clusters (PCA 2D)", xlabel="PC1", ylabel="PC2")  # ตั้งชื่อกราฟและแกน
    for i, name in enumerate(sorted(y.unique())):  # วนทีละคลาสจริง
        m = y == name  # เลือกเฉพาะแถวที่เป็นคลาสนี้
        ax[1].scatter(xy[m, 0], xy[m, 1], s=8, color=plt.cm.tab10(i), label=name)  # กราฟขวา: สีตาม label จริง
    ax[1].set(title="True labels (PCA 2D)", xlabel="PC1", ylabel="PC2")  # ตั้งชื่อกราฟและแกน
    ax[1].legend(markerscale=2, fontsize=8)  # แสดงคำอธิบายสีของแต่ละคลาส
    fig.tight_layout()  # จัดระยะไม่ให้ซ้อนกัน
    fig.savefig(os.path.join(FIG_DIR, "clusters_pca.png"), dpi=150)  # บันทึกเป็นไฟล์รูป
    plt.close(fig)  # ปิดรูป


def plot_heatmap(y, pred):  # วาด heatmap เทียบ label จริงกับกลุ่มที่ได้
    ct = pd.crosstab(y, pred)  # ตารางนับว่าแต่ละคลาสจริงตกอยู่กลุ่มไหนกี่แถว
    fig, ax = plt.subplots(figsize=(1.2 * ct.shape[1] + 3, 0.8 * ct.shape[0] + 2))  # ปรับขนาดรูปตามขนาดตาราง
    im = ax.imshow(ct.values, cmap="Blues")  # วาดเป็นสี ยิ่งเข้มยิ่งมีข้อมูลมาก
    ax.set_xticks(range(ct.shape[1]), ct.columns)  # ตั้งป้ายแกน x เป็นเลขกลุ่ม
    ax.set_yticks(range(ct.shape[0]), ct.index)  # ตั้งป้ายแกน y เป็นชื่อคลาสจริง
    ax.set(title="True label vs cluster", xlabel="cluster", ylabel="true label")  # ตั้งชื่อกราฟและแกน
    for i in range(ct.shape[0]):  # วนทุกแถวของตาราง
        for j in range(ct.shape[1]):  # วนทุกคอลัมน์ของตาราง
            ax.text(j, i, ct.values[i, j], ha="center", va="center")  # เขียนตัวเลขลงในแต่ละช่อง
    fig.colorbar(im)  # แสดงแถบสีบอกระดับ
    fig.tight_layout()  # จัดระยะไม่ให้ซ้อนกัน
    fig.savefig(os.path.join(FIG_DIR, "label_vs_cluster.png"), dpi=150)  # บันทึกเป็นไฟล์รูป
    plt.close(fig)  # ปิดรูป


def main():  # ฟังก์ชันหลักของไฟล์
    os.makedirs(FIG_DIR, exist_ok=True)  # สร้างโฟลเดอร์ figures/ ถ้ายังไม่มี
    X = pd.read_csv(os.path.join(RESULT_DIR, "X_processed.csv"))  # อ่านฟีเจอร์
    y = pd.read_csv(os.path.join(RESULT_DIR, "y.csv"))["label"]  # อ่าน label จริง
    pred = pd.read_csv(os.path.join(RESULT_DIR, "kmeans_best_labels.csv"))["cluster"]  # อ่านกลุ่มจาก best k

    plot_tuning()  # วาดกราฟ elbow/silhouette
    plot_scatter(X, y, pred)  # วาด scatter plot
    plot_heatmap(y, pred)  # วาด heatmap
    print("saved figures to", FIG_DIR)  # แจ้งว่าบันทึกเสร็จ


if __name__ == "__main__":  # รัน main() เมื่อสั่งรันไฟล์นี้โดยตรง
    main()
