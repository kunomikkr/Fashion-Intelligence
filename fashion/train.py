"""Fashionpedia 检测头迁移学习。冻结骨干和 RPN，仅更新分类与回归预测层。"""
import argparse
import json
import random
from pathlib import Path
import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn,FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor
from torchvision.ops import box_iou
from deep import split_files, CLASSES


def build(pretrained, side):
    net = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
        weights_backbone=None,min_size=side,max_size=int(side*1.6))
    net.requires_grad_(False)
    dim = net.roi_heads.box_predictor.cls_score.in_features
    net.roi_heads.box_predictor = FastRCNNPredictor(dim,len(CLASSES))
    return net


def sample(path, device, flip=False):
    path,(meta,rows)=path
    with Image.open(path) as f:
        im = f.convert('RGB')
    if im.size!=(meta['width'],meta['height']):
        raise ValueError(f'图片尺寸与标注不符: {path}')
    boxes=torch.tensor([x['bbox'] for x in rows],dtype=torch.float32)
    boxes[:,2:] += boxes[:,:2]
    boxes[:,0::2].clamp_(0,im.width)
    boxes[:,1::2].clamp_(0,im.height)
    if not (boxes[:,2:]>boxes[:,:2]).all():
        raise ValueError(f'无效标注框：{path}')
    if flip:
        im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        boxes[:,[0,2]]=im.width-boxes[:,[2,0]]
    return to_tensor(im).to(device),dict(boxes=boxes.to(device),
        labels=torch.tensor([x['category_id']+1 for x in rows],device=device))


@torch.inference_mode()
def evaluate(net, files, device):
    # 同图同类按置信度贪心匹配；每个真实框最多计一次。
    net.eval()
    counts=[0]*len(CLASSES)
    hits=[[] for _ in counts]
    for f in files:
        im,t=sample(f,device)
        p=net([im])[0]
        ious=box_iou(p['boxes'],t['boxes']).cpu()
        truth=t['labels'].tolist()
        used=set()
        for k in truth:
            counts[k]+=1
        for i in p['scores'].argsort(descending=True).tolist():
            k=int(p['labels'][i])
            options=[j for j,c in enumerate(truth) if c==k and j not in used]
            j=max(options,key=lambda j:float(ious[i,j]),default=None)
            ok=j is not None and float(ious[i,j])>=.5
            if ok:
                used.add(j)
            hits[k].append((float(p['scores'][i]),int(ok)))
    ap={}
    for k,n in enumerate(counts):
        if n==0:
            continue
        pairs=sorted(hits[k],key=lambda v:-v[0])
        tp=0
        prec=[]
        for i,(_,hit) in enumerate(pairs,1):
            tp+=hit
            prec.append(tp/i)
        best=area=0.
        for val,(_,hit) in zip(reversed(prec),reversed(pairs)):
            best=max(best,val)
            area+=best*hit/n
        ap[CLASSES[k]]=area
    return sum(ap.values())/len(ap),ap


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--train',type=int,default=200)
    p.add_argument('--val',type=int,default=50)
    p.add_argument('--side',type=int,default=480)
    p.add_argument('--out',type=Path,default=Path('runs_fp'))
    args=p.parse_args()
    if min(args.train,args.val,args.epochs,args.side)<1:
        p.error('样本上限、轮数和尺寸均须为正数')
    torch.manual_seed(42)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    random.seed(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    train=split_files(args.root,'train',args.train,42)
    val=split_files(args.root,'val',args.val,42)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'split.json').write_text(json.dumps({'train':[f.name for f,_ in train],
        'validation':[f.name for f,_ in val]},indent=2))
    net=build(True,args.side).to(device)
    optimizer=torch.optim.AdamW(net.roi_heads.box_predictor.parameters(),lr=.0005)
    history=[]
    best=-1
    for epoch in range(1,args.epochs+1):
        net.train()
        net.backbone.eval()
        random.shuffle(train)
        loss_sum=0.
        for i,path in enumerate(train,1):
            image,target=sample(path,device,random.random()<.5)
            losses=net([image],[target])
            loss=losses['loss_classifier']+losses['loss_box_reg']
            if not torch.isfinite(loss):
                raise ValueError(path)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum+=loss.item()
            if i%20==0:
                print(epoch,i,len(train),loss_sum/i,flush=True)
        score,ap=evaluate(net,val,device)
        history.append(dict(epoch=epoch,loss=loss_sum/len(train),mAP50=score,AP50=ap))
        print(history[-1],flush=True)
        (args.out/'metrics.json').write_text(json.dumps(history,indent=2))
        if score>best:
            best=score
            torch.save(dict(side=args.side,head=net.roi_heads.box_predictor.state_dict()),args.out/'best.pt')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,key in zip(axes,['loss','mAP50']):
        ax.plot([h['epoch'] for h in history],[h[key] for h in history],'o-')
        ax.set(xlabel='Epoch',title=key)
    fig.tight_layout()
    fig.savefig(args.out/'curves.png')


if __name__=='__main__':
    main()
