"""Log device-wide GPU and WSL guest memory during one isolated training run."""
import csv
import subprocess
import sys
import time
from pathlib import Path


def memory_mib():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, _, value = line.partition(":")
            if key in {"MemTotal", "MemAvailable"}:
                info[key] = int(value.split()[0])
    return (info["MemTotal"] - info["MemAvailable"]) / 1024


def main():
    output, *command = sys.argv[1:]
    if not command:
        sys.exit("usage: python monitor_smoke.py samples.csv bash run_train.sh ...")
    with Path(output).open("x", newline="", buffering=1) as f:
        rows = csv.writer(f)
        rows.writerow(["elapsed_s", "gpu_mib", "gpu_total_mib", "gpu_c", "wsl_mib"])
        clock = time.monotonic
        start = clock()
        with subprocess.Popen(command) as run:
            while True:
                values = subprocess.check_output([
                    "nvidia-smi", "-i", "0", "--query-gpu=memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ], text=True).strip().split(",")
                rows.writerow([round(clock() - start, 3), *map(int, values), memory_mib()])
                if run.poll() is not None:
                    return run.returncode
                time.sleep(0.5)


if __name__ == "__main__":
    sys.exit(main())
