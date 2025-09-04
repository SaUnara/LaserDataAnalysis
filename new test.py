import os
from PyQt6.QtWidgets import (QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QFileDialog, QProgressBar, QLabel, QMessageBox, QLineEdit, QHBoxLayout, QTreeWidgetItem)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject
from PyQt6.QtWidgets import QTreeWidget
import sys
import shutil
import subprocess
import platform
import pandas as pd
import matplotlib.pyplot as plt
import glob

csv_files = glob.glob(r"C:\Users\maoya\Desktop\final edited\paired laser_weiter\Features\254Columns\Non-Dropped Features/*.csv")
results = []

for file in csv_files:
    # 读取 CSV
    df = pd.read_csv(file)
    df = df.iloc[:, :-2]  # 去除最后两列

    # Calculate IQR
    Q1 = df.quantile(q=0.25, axis=0)
    Q3 = df.quantile(q=0.75, axis=0)
    IQR = Q3 - Q1
    # Determine the boundaries of outliers
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    mask = ~(
            (df < (Q1 - 1.5 * IQR)) |
            (df > (Q3 + 1.5 * IQR))
    ).any(axis=1)
    # outlier_mask = (df < lower_bound) | (df > upper_bound)
    # 用 mask 筛选掉异常值行
    df_after = df[mask]

    # 保存结果
    results.append({
        "file": os.path.basename(file),  # 只保存文件名
        "before_rows": len(df),
        "after_rows": len(df_after)
    })
# 结果汇总成一个 DataFrame
df_summary = pd.DataFrame(results)
Folder = r'C:\Users\maoya\Desktop\Input'
filename = "IQR_summary.csv"
filepath = os.path.join(Folder, filename)
df_summary.to_csv(filepath, index=False)

# Folder = r'C:\Users\maoya\Desktop\Input'
# path = r'C:\Users\maoya\Desktop\Input\Input.csv'
# df = pd.read_csv(path)
# col = df.columns.tolist()
#
# # for col in df.columns:
# #     plt.figure(figsize=(6,4))  # 每一列单独一个图
# #     df[col].plot(kind='hist', bins=30, edgecolor='black')
# #     plt.title(f"Histogram of {col}")
# #     plt.xlabel(col)
# #     plt.ylabel("Frequency")
# #     plt.grid(True)
# #
# #     # 保存图片，文件名中避免特殊字符
# #     filename = f"Histogram of {col}.png".replace("/", "_").replace("\\", "_")
# #     filepath = os.path.join(Folder, filename)
# #     plt.savefig(filepath, dpi=300, bbox_inches="tight")
# #     plt.close()
#
# # Calculate IQR
# Q1 = df.quantile(q=0.25, axis=0)
# Q3 = df.quantile(q=0.75, axis=0)
# IQR = Q3 - Q1
# # Determine the boundaries of outliers
# lower_bound = Q1 - 1.5 * IQR
# upper_bound = Q3 + 1.5 * IQR
# mask = ~(
#         (df < (Q1 - 1.5 * IQR)) |
#         (df > (Q3 + 1.5 * IQR))
# ).any(axis=1)
# outlier_mask = (df < lower_bound) | (df > upper_bound)
# # 用 mask 筛选掉异常值行
# df_after = df[mask]
# outliers = df[outlier_mask]
#
# Results = pd.DataFrame({
#     "Col": col,
#     "Q1": Q1,
#     "Q3": Q3,
#     "IQR": IQR,
#     "lower_bound": lower_bound,
#     "upper_bound": upper_bound,
#     "before_IQR_rows": len(df),
#     "after_IQR_rows": len(df_after)
# })
#
# filename = "Results.csv"
# filename_outlier = "Outliers.csv"
# filepath = os.path.join(Folder, filename)
# filepath_outlier = os.path.join(Folder, filename_outlier)
# Results.to_csv(filepath, index=False)
# outliers.to_csv(filepath_outlier, index=False)