"""两个检测器在未用于选轮的其余验证图上进行一次配对比较。"""
import json, torch
from train_v2 import ROOT,build,restore,split_files,evaluate,save_json

def main():
    used=set()
    for folder in ('runs_fp','runs_v2','runs_fp/check','runs_fp/pilot'):
        f=ROOT/folder/'split.json'
        if f.is_file():
            used.update(json.loads(f.read_text(encoding='utf8'))['validation'])
    files=[item for item in split_files(ROOT/'data','val',10**7,42) if item[0].name not in used]
    if not files:raise SystemExit('没有剩余的验证图片。')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    report={'files':[p.name for p,r in files]}
    for folder in ('runs_fp','runs_v2'):
        state=torch.load(ROOT/folder/'best.pt',map_location='cpu',weights_only=True)
        net=build(True,state['side'])
        if folder=='runs_fp':
            net.roi_heads.box_predictor.load_state_dict(state['head'])
        else:restore(net,state)
        score,ap=evaluate(net.to(device),files,device)
        report[folder]=dict(side=state['side'],mAP50=score,AP50=ap)
        print(folder,len(files),'mAP50',score,flush=True)
        del net
    save_json(ROOT/'runs_v2/extra_validation.json',report)
if __name__=='__main__':
    main()
