import subprocess
from pathlib import Path

# 获取项目目录
ROOT = Path(__file__).resolve().parent

# 获取虚拟环境中的 Python
python = ROOT / ".venv" / "Scripts" / "python.exe"

# 启动 Streamlit 网页
subprocess.run([
    str(python),
    "-m",
    "streamlit",
    "run",
    str(ROOT / "app.py")
], cwd=ROOT)