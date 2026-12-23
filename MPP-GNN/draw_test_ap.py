import json
import matplotlib.pyplot as plt
import os
import pandas as pd
import numpy as np
import matplotlib

# 设置字体支持
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# Define paths to the stats.json files for each optimizer (rank0 folders)
base_path = os.path.dirname(os.path.abspath(__file__))
result_dirs = sorted([
    d for d in os.listdir(base_path)
    if d.startswith("results_") and not "rank" in d and os.path.isdir(os.path.join(base_path, d))
])

if not result_dirs:
    raise FileNotFoundError("No result folders found in the current directory.")

def normalize_optimizer_name(folder_name: str) -> str:
    return folder_name.replace("results_", "").lower()

optimizers = [normalize_optimizer_name(d) for d in result_dirs]
json_paths = [os.path.join(base_path, folder, "test", "stats.json") for folder in result_dirs]

# 检查文件是否存在
for opt, path in zip(optimizers, json_paths):
    if not os.path.exists(path):
        print(f"Warning: File does not exist: {path}")
    else:
        print(f"File exists: {path}")

# Function to load JSON Lines data
def load_jsonl_data(file_path):
    try:
        if not os.path.exists(file_path):
            print(f"File does not exist: {file_path}")
            return None
            
        data = []
        with open(file_path, 'r') as f:
            for i, line in enumerate(f):
                try:
                    data.append(json.loads(line.strip()))
                except json.JSONDecodeError as e:
                    print(f"JSON parsing error in file {file_path} at line {i+1}: {e}")
                    print(f"Problematic line content: {line.strip()}")
        
        print(f"Successfully loaded {len(data)} records from {file_path}")
        return data
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

# Load data for each optimizer
data = {}
for opt, path in zip(optimizers, json_paths):
    data[opt] = load_jsonl_data(path)

# Print loading status
for opt, json_list in data.items():
    print(f"Optimizer {opt} loaded data count: {len(json_list) if json_list else 0}")

# Extract AP values and epochs
acc_data = {}
for opt, json_list in data.items():
    if json_list:
        epochs = []
        aps = []
        for entry in json_list:
            if 'epoch' in entry and 'ap' in entry:
                epochs.append(entry['epoch'])
                aps.append(entry['ap'])
            else:
                print(f"Warning: Optimizer {opt} has entry missing 'epoch' or 'ap': {entry}")
        
        if epochs and aps:
            acc_data[opt] = {
                'epochs': epochs,
                'ap': aps
            }
            print(f"Optimizer {opt} extracted {len(epochs)} data points")
        else:
            print(f"Warning: Optimizer {opt} failed to extract valid epoch and ap data")

# Check if data was extracted correctly
for opt, values in acc_data.items() if acc_data else {}:
    print(f"Optimizer {opt} data range:")
    print(f"  Epochs: from {min(values['epochs'])} to {max(values['epochs'])}")
    print(f"  AP: from {min(values['ap']):.6f} to {max(values['ap']):.6f}")

# Create a DataFrame for easier plotting
df_list = []
for opt, values in acc_data.items():
    df = pd.DataFrame({
        'epoch': values['epochs'],
        'ap': values['ap'],
        'optimizer': opt
    })
    df_list.append(df)

if df_list:
    df_all = pd.concat(df_list, ignore_index=True)
    
    # 创建图表
    plt.figure(figsize=(10, 6))
    
    # 设置更好看的样式
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    markers = ['o', 's', '^', 'D']  # 不同优化器使用不同的标记
    line_styles = ['-', '--', ':', '-.']  # 不同的线型
    label_map = {
        "adamw": "AdamW",
        "ball": "Heavy Ball",
        "nadamw": "NadamW",
        "nesterov": "Nesterov"
    }
    optimizer_labels = {opt: label_map.get(opt, opt.capitalize()) for opt in optimizers}
    
    # 定义标记的显示间隔（每隔多少个epoch显示一个标记）
    marker_interval = 5  # 可以根据实际情况调整
    
    # 绘制图表 (使用常规坐标)
    for i, opt in enumerate(optimizers):
        if opt in acc_data:
            subset = df_all[df_all['optimizer'] == opt]
            epochs = subset['epoch'].values
            ap_values = subset['ap'].values
            
            # 检查是否有无效值
            if np.isnan(ap_values).any() or np.isinf(ap_values).any():
                print(f"Warning: Optimizer {opt} has NaN or Inf values in AP!")
                # 清理无效值
                valid_indices = ~(np.isnan(ap_values) | np.isinf(ap_values))
                epochs = epochs[valid_indices]
                ap_values = ap_values[valid_indices]
                print(f"  {len(epochs)} valid data points remain after cleaning")
            
            if len(epochs) == 0:
                print(f"Error: Optimizer {opt} has no valid data points to plot")
                continue
                
            # 计算需要显示标记的点
            marker_indices = np.arange(0, len(epochs), marker_interval)
            
            # 绘制连续线条
            plt.plot(epochs, ap_values, 
                     label=optimizer_labels.get(opt, opt), 
                     linewidth=2, 
                     linestyle=line_styles[i % len(line_styles)],
                     color=colors[i % len(colors)])
            
            # 在特定间隔添加标记
            plt.plot(epochs[marker_indices], ap_values[marker_indices], 
                     linestyle='none',
                     marker=markers[i % len(markers)],
                     markersize=8,
                     markerfacecolor='white',
                     markeredgecolor=colors[i % len(colors)],
                     markeredgewidth=1.5,
                     color=colors[i % len(colors)])
            
            print(f"Successfully plotted optimizer {opt}")
        else:
            print(f"Warning: Optimizer {opt} has no available data, skipping")
    
    # 添加图表细节（英文标签）
    plt.title('Training AP Comparison for Molecular Property Prediction', fontsize=16)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('AP', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 设置Y轴范围，让 AP 图更清晰
    # 找出所有数据中的最小 AP 和最大 AP
    min_ap = min([min(values['ap']) for values in acc_data.values()])
    max_ap = max([max(values['ap']) for values in acc_data.values()])
    
    # 设置Y轴范围，稍微留出一些边距
    y_margin = (max_ap - min_ap) * 0.1
    plt.ylim(max(0, min_ap - y_margin), min(1.0, max_ap + y_margin))
    
    plt.legend(fontsize=12)
    plt.tight_layout()
    
    # 保存图像
    output_path = os.path.join(base_path, "optimizer_train_ap_comparison.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Plot saved to: {output_path}")
else:
    print("No valid data found to create the plot.")
