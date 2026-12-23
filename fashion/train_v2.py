"""在 fashion 下运行；沿用 train.py 的类别、评价函数和已有 split。"""
import json, random, time, math, argparse
from pathlib import Path
from collections import Counter
import torch
from train import build, sample, evaluate
from deep import split_files, CLASSES

ROOT=Path(__file__).resolve().parent

def save_json(file, obj):
    file.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')

def configure(net):
    # 原 ResNet 保持冻结；联合优化多尺度特征、区域提议、区域特征层、分类和回归。
    groups=[]
    for layer,lr in [(net.backbone.fpn,1e-5),(net.rpn.head,1e-5),
                     (net.roi_heads.box_head,3e-5),(net.roi_heads.box_predictor,1e-4)]:
        layer.requires_grad_(True)
        groups.append(dict(params=list(layer.parameters()),lr=lr))
    return torch.optim.AdamW(groups,weight_decay=1e-4)

def restore(net,state):
    if state['classes']!=CLASSES:
        raise ValueError('类别顺序不同')
    expected={k for k in net.state_dict() if k.startswith(('backbone.fpn.','rpn.head.','roi_heads.box_head.','roi_heads.box_predictor.'))}
    if set(state['layers'])!=expected:
        raise ValueError('升级权重与本机模型结构不一致')
    net.load_state_dict(state['layers'],strict=False)
    return net

def checkpoint(net,side,epoch,score):
    return dict(side=side,epoch=epoch,mAP50=score,classes=CLASSES,
                layers={k:p.detach().cpu() for k,p in net.named_parameters() if p.requires_grad})

def select(pool,old_names,n):
    byname={p.name:(p,r) for p,r in pool}
    selected=[byname[name] for name in old_names[:n]]
    ids=lambda item:set(r['category_id'] for r in item[1][1])
    count=Counter(c for pair in selected for c in ids(pair))
    # 加入原训练集以外的不同图片；少数类提高抽中概率，最多 4 倍。
    rng=random.Random(42)
    def rank(pair):
        weight=max(min(4,math.sqrt(max(count.values())/max(1,count[c]))) for c in ids(pair))
        return -math.log(max(1e-12,rng.random()))/weight
    existing=set(old_names)
    add=sorted((pair for pair in pool if pair[0].name not in existing),key=rank)
    return selected+add[:n-len(selected)]

def epoch_step(net,training,device,opt,sched,acc=4):
    net.train()
    net.backbone.body.eval()
    random.shuffle(training)
    opt.zero_grad(set_to_none=True)
    running=0.
    for i,pair in enumerate(training):
        x,t=sample(pair,device,random.random()<.5)
        losses=net([x],[t])
        loss=sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f'损失异常：{pair[0]}')
        (loss/min(acc,len(training)-i//acc*acc)).backward()
        running+=loss.item()
        if (i+1)%acc==0 or i+1==len(training):
            torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if (i+1)%50==0:
            print(i+1,'/',len(training),'loss',round(running/(i+1),4),flush=True)
    return running/len(training)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--side',type=int,default=640)
    parser.add_argument('--train',type=int,default=6000)
    parser.add_argument('--epochs',type=int,default=6)
    args=parser.parse_args()
    n,epochs=(32,1) if args.quick else (args.train,args.epochs)
    if n<=0 or epochs<=0 or args.side<128: parser.error('样本数和轮数应为正数，短边至少128')
    old=ROOT/'runs_fp'
    out=ROOT/('runs_v2_check' if args.quick else 'runs_v2')
    if (out/'best.pt').exists() and not args.quick:
        raise SystemExit('已有 runs_v2，请先重命名该目录，避免覆盖。')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('设备:',torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',flush=True)
    if device=='cpu' and not args.quick:raise SystemExit('正式训练需 CUDA。请选原 .venv 解释器。')
    torch.set_num_threads(4)
    random.seed(42);torch.manual_seed(42)
    split=json.loads((old/'split.json').read_text(encoding='utf8'))
    initial=torch.load(old/'best.pt',map_location='cpu',weights_only=True)
    pool=split_files(ROOT/'data','train',10**7,42)
    training=select(pool,split['train'],n)
    del pool
    val={p.name:(p,r) for p,r in split_files(ROOT/'data','val',10**7,42)}
    valid=[val[name] for name in split['validation'][:8 if args.quick else None]]
    names=[p.name for p,r in training]
    if len(set(names))!=n or set(names)&set(val):raise ValueError('请检查训练样本数量与数据划分')
    out.mkdir(exist_ok=True)
    save_json(out/'split.json',dict(train=names,validation=[p.name for p,r in valid]))
    save_json(out/'config.json',dict(device=device,side=args.side,epochs=epochs,train=n,val=len(valid),seed=42,
              counts=Counter(CLASSES[r['category_id']+1] for p,(_,rows) in training for r in rows)))
    net=build(True,args.side)
    net.roi_heads.box_predictor.load_state_dict(initial['head'])
    net.to(device)
    opt=configure(net)
    steps=math.ceil(n/4)*epochs
    def ratio(i):
        warm=min(150,max(1,steps//10))
        if i<warm:return .1+.9*i/warm
        return .1+.45*(1+math.cos(math.pi*(i-warm)/max(1,steps-warm)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,ratio)
    hist=[];best=-1;best_epoch=0
    for ep in range(1,epochs+1):
        start=time.perf_counter()
        print('Epoch',ep,'/',epochs,flush=True)
        loss=epoch_step(net,training,device,opt,sched)
        score,ap=evaluate(net,valid,device)
        hist.append(dict(epoch=ep,loss=loss,mAP50=score,AP50=ap,seconds=time.perf_counter()-start))
        save_json(out/'metrics.json',hist)
        if score>best:
            best,best_epoch=score,ep
            torch.save(checkpoint(net,args.side,ep,best),out/'writing.pt')
            (out/'writing.pt').replace(out/'best.pt')
        print('本轮 mAP50:',round(score,5),'最佳轮次:',best_epoch,flush=True)
        if ep-best_epoch>=3:break
    print('结果目录:',out)
    if not args.quick:
        prior=max(json.loads((old/'metrics.json').read_text(encoding='utf8')),key=lambda r:r['mAP50'])
        comp=dict(old=prior,new=hist[best_epoch-1],difference_points=(best-prior['mAP50'])*100)
        save_json(out/'comparison.json',comp)
        print('同一验证集变化（百分点）:',round(comp['difference_points'],3))
        print('建议先使用', '新版' if best>prior['mAP50'] else '旧版')
if __name__=='__main__':
    main()
