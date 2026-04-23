#!/usr/bin/env python3
import subprocess, time, os

LOG = os.path.expanduser("~/CS156/experiments/monitor_status.txt")

while True:
    now = time.strftime("%H:%M:%S")
    img_count = subprocess.run(["pgrep", "-c", "-f", "train_image_dit"], capture_output=True, text=True).stdout.strip() or "0"
    cpu_count = subprocess.run(["pgrep", "-c", "-f", "cpu_epsilon"], capture_output=True, text=True).stdout.strip() or "0"
    gpu_info = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    
    img_last = cpu_last = ""
    try:
        for line in open(os.path.expanduser("~/CS156/experiments/train_image_dit.log")):
            if "Epoch" in line: img_last = line.strip()
    except: pass
    try:
        for line in open(os.path.expanduser("~/CS156/experiments/cpu_epsilon_test.log")):
            if any(k in line for k in ["Epoch","stats","Saved"]): cpu_last = line.strip()
    except: pass
    
    status = f"[{now}] IMG:{img_count} CPU:{cpu_count} GPU:{gpu_info}
IMG: {img_last}
CPU: {cpu_last}
"
    with open(LOG, "w") as f: f.write(status)
    time.sleep(30)
