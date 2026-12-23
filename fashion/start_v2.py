from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
python=root/'.venv/Scripts/python.exe'
python=str(python) if python.exists() else sys.executable
if not (root/'train.py').is_file():
    raise SystemExit('请将升级包中的 .py 文件放在 fashion 目录，与原 train.py 同级。')
print('1 检查训练流程（32张，1轮）\n2 正式训练（6000张，最多6轮）\n3 运行新版网页\n4 额外验证集对比（训练后运行）')
choice=input('请输入 1、2、3 或 4，回车确认：').strip()
cmds={'1':['train_v2.py','--quick'],'2':['train_v2.py'],'3':['-m','streamlit','run','app_v2.py'],'4':['compare_v2.py']}
if choice in cmds:
    sys.exit(subprocess.call([python,*cmds[choice]],cwd=root))
