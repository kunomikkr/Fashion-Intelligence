from pathlib import Path
import io,json,time,zipfile,hashlib
import numpy as np
import streamlit as st
import torch
from PIL import Image,ImageOps
from torchvision.transforms.functional import to_tensor
from models import Detector,HumanParser,ClothesParser
from main import draw_boxes
from fusion_v2 import refine
from analysis import analyze,overlap,PALETTE,ZH
from deep import ground_truth,CLASSES,index

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='衣色 · 服装解析',layout='wide')
torch.set_num_threads(min(torch.get_num_threads(),4))


HEAD = ROOT/'runs_v2/best.pt'
OLD = ROOT/'runs_fp/best.pt'
def choose_detector():
    choices = ['原版微调'] if OLD.is_file() else []
    if HEAD.is_file():
        choices.append('新版微调')
    choices.append('仅基础检测')
    result = st.sidebar.radio('服装检测器', choices)
    return {'原版微调':'old','新版微调':'v2','仅基础检测':False}[result]

def weight_file(custom):
    return HEAD if custom=='v2' else OLD

@st.cache_resource
def load(kind,device,stamp=0,version=False):
    if kind=='head':
        from train import build
        state=torch.load(weight_file(version),map_location='cpu',weights_only=True)
        net=build(True,state['side'])
        if version=='v2':
            from train_v2 import restore
            restore(net,state)
        else:
            net.roi_heads.box_predictor.load_state_dict(state['head'])
        return net.to(device).eval()
    return {'detect':Detector,'human':HumanParser,'clothes':ClothesParser}[kind](device)


@torch.inference_mode()
def predict(im,device,extra,custom):
    report={}
    results={}
    for kind in ['detect','human']+(['clothes'] if extra else [])+(['head'] if custom else []):
        model=load(kind,device,weight_file(custom).stat().st_mtime_ns,custom) if kind=='head' else load(kind,device)
        start=time.perf_counter()
        if kind=='head':
            p=model([to_tensor(im).to(device)])[0]
            out=[dict(label=CLASSES[i],score=s,box=b) for i,s,b in
                 zip(p['labels'].tolist(),p['scores'].tolist(),p['boxes'].tolist())]
        elif kind=='detect':
            out=model(im,.05)
        else:
            out=model(im)[0]
        results[kind]=out
        report[kind]=round((time.perf_counter()-start)*1000,1)
    return results,report


def overlay(im,mask,colors,alpha):
    arr=np.array(im)
    for key,color in colors.items():
        arr[mask==key]=list(bytes.fromhex(color[1:]))
    return Image.blend(im,Image.fromarray(arr),alpha)


import csv

VALIDATION = ROOT / 'data/annotations/instances_attributes_val2020.json'
METRICS = ['原始IoU', '融合IoU', '原始Dice', '融合Dice']
FIELDS = ['序号','文件名','识别','评价','标注ID',*METRICS,'人物框数','检测ms','人体ms','服饰ms','微调ms','备注']


@st.cache_resource(max_entries=1)
def validation_index(path, stamp):
    return index(Path(path))


def csv_bytes(rows, fields):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        # 防止文件名被 Excel 当作公式。
        writer.writerow({k: "'" + v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@'))
                         else v for k,v in row.items()})
    return buf.getvalue().encode('utf-8-sig')


def png(im):
    stream = io.BytesIO()
    im.save(stream,format='PNG')
    return stream.getvalue()


def process_photo(data, row, records, problem, device, custom, th, alpha):
    with Image.open(io.BytesIO(data)) as src:
        original = src.size
        orientation = src.getexif().get(274,1)
        im = ImageOps.exif_transpose(src).convert('RGB')
    im.thumbnail((1600,1600))
    out, ms = predict(im, device, True, custom)
    boxes = [b for k in ('detect','head') for b in out.get(k,[]) if b['score']>=th]
    person, raw = out['human'], out['clothes']
    fused = refine(raw, person)
    human = overlay(im,person,{1:'#00bba6'},alpha)
    merged = overlay(im,fused,PALETTE,alpha)
    images = dict(original=im,detection=draw_boxes(im,boxes),human=human,
                  combined=draw_boxes(human,boxes),raw=overlay(im,raw,PALETTE,alpha),
                  fused=merged,outfit=draw_boxes(merged,boxes),
                  human_mask=Image.fromarray(person),raw_mask=Image.fromarray(raw),
                  fused_mask=Image.fromarray(fused))
    row.update({'识别':'成功','人物框数':sum(b['label']=='person' for b in boxes),
                '检测ms':ms['detect'],'人体ms':ms['human'],'服饰ms':ms['clothes'],
                '微调ms':ms.get('head'),'备注':'' if person.any() else '无人体，保留原分割'})
    stats = analyze(im, fused)
    scores = {}
    record = records.get(row['文件名'])
    if problem:
        row['评价'] = problem
    elif not record:
        row['评价'] = '未匹配验证标注，请用原名 JPG'
    elif orientation != 1:
        row['评价'] = '图片方向与标注待核对'
    else:
        try:
            truth = ground_truth(record,original)
            truth = Image.fromarray(truth).resize(im.size,Image.Resampling.NEAREST)
            images['truth_mask'] = truth
            images['truth'] = overlay(im,np.asarray(truth),{1:'#00afbc'},alpha)
            row['标注ID'] = record[0]['id']
            for key, mask in [('原始',raw),('融合',fused)]:
                scores[key] = overlap(np.isin(mask,[4,5,6,7]),np.asarray(truth))
            if all(scores.values()):
                for key, pair in scores.items():
                    for metric, value in pair.items():
                        row[key+metric] = value
                row['评价'] = '已评价'
            else:
                row['评价'] = '评价区域为空'
        except Exception as exc:
            row['评价'] = '标注异常：'+str(exc)[:120]
    detail = dict(summary=row,boxes=boxes,ms=ms,device=device,custom=bool(custom),detector_version=custom or "base",fusion_method="protect_v2",
                  threshold=th,opacity=alpha,labels=ZH,palette=PALETTE,
                  statistics=stats,basis='融合后',scores=scores,original_size=original,
                  processed_size=im.size,sha256=hashlib.sha256(data).hexdigest())
    files = {key+'.png':png(img) for key,img in images.items()}
    files['details.json'] = json.dumps(detail,ensure_ascii=False,indent=2)
    return files,stats


def batch_export(items,records,problem,options,progress):
    rows, colors = [], []
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for i,(name,source) in enumerate(items,1):
            progress(i-1,name)
            row = {'序号':i,'文件名':name}
            try:
                data = source.read_bytes() if isinstance(source,Path) else source.getvalue()
                files,stats = process_photo(data,row,records,problem,*options)
            except Exception as exc:
                row = {'序号':i,'文件名':name,'识别':'失败','评价':'跳过',
                       '备注':type(exc).__name__+'：'+str(exc)[:180]}
            else:
                for key,value in files.items():
                    archive.writestr(f'{i:02d}/'+key,value)
                colors.extend({'序号':i,'文件名':name,**r} for r in stats)
                del files
            rows.append(row)
        valid = [r for r in rows if r['评价']=='已评价']
        avg = {k:round(sum(r[k] for r in valid)/len(valid),6) if valid else None for k in METRICS}
        totals = {'总数':len(rows),'成功':sum(r['识别']=='成功' for r in rows),'有效评价数':len(valid),**avg}
        summary = csv_bytes(rows,FIELDS)
        archive.writestr('summary.csv',summary)
        archive.writestr('averages.csv',csv_bytes([totals],list(totals)))
        archive.writestr('colors.csv',csv_bytes(colors,['序号','文件名','类别','像素数','可见占比%','主色','主色占该类%']))
    return rows,totals,summary,buf.getvalue()


def batch_page():
    local = st.sidebar.radio('图片来源',['多选上传','读取 experiment_images'])
    if local == '多选上传':
        uploads = st.sidebar.file_uploader('选择多张原图',type=['jpg','jpeg','png','webp'],
                                           accept_multiple_files=True,key='multi')
        items = [(f.name,f) for f in uploads]
    else:
        folder = ROOT/'experiment_images'
        items = [(p.name,p) for p in sorted(folder.glob('*')) if p.is_file()
                 and p.suffix.lower() in ('.jpg','.jpeg','.png','.webp')]
        st.sidebar.button('刷新文件列表')
    device = 'cuda' if torch.cuda.is_available() and not st.sidebar.checkbox('仅用 CPU',key='bcpu') else 'cpu'
    custom = choose_detector()
    th = st.sidebar.slider('检测置信度',.05,.95,.55,.05)
    alpha = st.sidebar.slider('叠加透明度',.0,1.,.53,.01)
    options = (device,custom,th,alpha)
    st.caption(f'{device.upper()} · 逐张执行检测、人体分割、服装细分与融合配色。仅原名、原尺寸的验证集图片可参与评分。')
    if not 1 <= len(items) <= 20:
        st.info('请选择 1–20 张图片，或放入 fashion/experiment_images 后刷新。')
        return
    if len({name.lower() for name,_ in items}) != len(items):
        st.warning('存在重复文件名，请移除重复项。')
        return
    stamp = VALIDATION.stat().st_mtime_ns if VALIDATION.is_file() else None
    key = (options,stamp,weight_file(custom).stat().st_mtime_ns if custom else None,
           tuple((n,p.stat().st_mtime_ns if isinstance(p,Path) else hashlib.sha256(p.getvalue()).digest()) for n,p in items))
    with st.expander(f'已选 {len(items)} 张 · 查看文件名'):
        for i,(n,_) in enumerate(items,1):
            st.text(f'{i:02d}  {n}')
    if not stamp:
        st.warning('缺少 data/annotations/instances_attributes_val2020.json，仍可识别，但不计算重叠度。')
    if st.button('开始批量识别',type='primary'):
        st.session_state.pop('batch_result',None)
        bar = st.progress(0,text='读取验证标注…')
        records,problem = {},'缺少验证标注'
        if stamp:
            try:
                records = validation_index(str(VALIDATION),stamp)
                problem = ''
            except Exception as exc:
                problem = '标注读取失败：'+str(exc)[:120]
        def update(i,name):
            bar.progress(i/len(items),text=f'正在处理 {i+1}/{len(items)} · {name}')
        result = batch_export(items,records,problem,options,update)
        st.session_state.batch_result = (key,result)
        bar.progress(1.0,text='批次处理结束')
    saved = st.session_state.get('batch_result')
    if not saved or saved[0]!=key:
        return
    rows,totals,summary,bundle = saved[1]
    success = [r for r in rows if r['识别']=='成功']
    st.subheader(f"识别成功 {len(success)}/{len(rows)} · 有效评价 {totals['有效评价数']} 张")
    if totals['有效评价数']:
        for col,k in zip(st.columns(4),METRICS):
            col.metric('平均'+k,f'{totals[k]:.4f}')
    st.caption('仅对两种结果都可评分的图片取算术平均；空白不计零。评分为不含配饰的衣物前景重叠度。')
    st.dataframe(rows,use_container_width=True,hide_index=True)
    a,b = st.columns(2)
    a.download_button('下载全部结果 ZIP',bundle,'fashion_batch.zip','application/zip')
    b.download_button('下载逐图 CSV',summary,'summary.csv','text/csv')
    if not success:
        st.error('未成功识别，请检查表格备注中的报错。')
        return
    selected = st.selectbox('查看单张结果',[f"{r['序号']:02d} · {r['文件名']}" for r in success])
    prefix = selected.split(' · ')[0]+'/'
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        for group in [[('original','输入'),('detection','目标检测'),('human','人体分割'),('combined','检测叠加')],
                      [('raw','原始服饰'),('fused','保护式融合'),('outfit','融合与检测'),('truth','真实标注')]]:
            for col,(k,label) in zip(st.columns(4),group):
                path = prefix+k+'.png'
                if path in archive.namelist():
                    col.image(archive.read(path),caption=label,use_container_width=True)
        detail = json.loads(archive.read(prefix+'details.json'))
        if detail['statistics']:
            st.markdown('　'.join(f"""<span style="border-left:24px solid {r['主色']}"> {r['类别']} {r['主色']}</span>""" for r in detail['statistics']),unsafe_allow_html=True)
            st.dataframe(detail['statistics'],hide_index=True,use_container_width=True)


def run():
    st.title('衣色 · 时尚图像解析')
    st.sidebar.caption('新版采用保护式融合，保留连接人体的衣摆。')
    st.caption('从人物轮廓到服装配色  /  Faster R-CNN · DeepLabV3 · SegFormer')
    if st.sidebar.radio('识别模式',['批量识别','单张识别'],horizontal=True)=='批量识别':
        batch_page()
        return
    f=st.sidebar.file_uploader('选择穿搭照片',type=['jpg','jpeg','png','webp'])
    extra=st.sidebar.checkbox('启用服装细分与配色',False)
    custom = choose_detector()
    device='cuda' if torch.cuda.is_available() and not st.sidebar.checkbox('仅用 CPU') else 'cpu'
    st.sidebar.caption('计算设备：'+device.upper())
    th=st.sidebar.slider('检测置信度下限',.05,.95,.55,.05)
    alpha=st.sidebar.slider('分割不透明度',.0,1.,.53,.01)
    gt=ROOT/'data/annotations/instances_attributes_val2020.json'
    if not f:
        st.info('从左侧上传一张照片。首次运行请联网下载权重。建议先跑基础模式，再开启服装细分。')
        return
    src=Image.open(f)
    original=src.size
    im=ImageOps.exif_transpose(src).convert('RGB')
    im.thumbnail((1600,1600))
    key=(hashlib.sha256(f.getvalue()).hexdigest(),device,extra,custom,weight_file(custom).stat().st_mtime_ns if custom else 0)
    if st.sidebar.button('开始识别',type='primary'):
        with st.spinner('正在加载模型并识别图片…'):
            st.session_state.last=(key,predict(im,device,extra,custom))
    if 'last' not in st.session_state or st.session_state.last[0]!=key:
        st.image(im,width=min(480,im.width))
        st.caption('点击左侧「开始识别」。')
        return
    outputs,ms=st.session_state.last[1]
    boxes=[b for k in ('detect','head') for b in outputs.get(k,[]) if b['score']>=th]
    person=outputs['human']
    human=overlay(im,person,{1:'#00bba6'},alpha)
    panels={'original':im,'detection':draw_boxes(im,boxes),'human':human,
            'combined':draw_boxes(human,boxes)}
    masks={'human_mask':Image.fromarray(person)}
    info=dict(boxes=boxes,ms=ms,threshold=th,opacity=alpha,device=device,detector_version=custom or "base",fusion_method="protect_v2")
    cols=st.columns(4)
    for col,(name,img) in zip(cols,panels.items()):
        col.image(img,caption={'original':'输入','detection':'目标检测','human':'人体分割',
                               'combined':'检测与人体叠加'}[name],use_container_width=True)
    st.caption('本次推理耗时（毫秒，不含加载权重）：'+str(ms))
    if extra:
        raw=outputs['clothes']
        fused=refine(raw,person)
        if not person.any():
            st.warning('没有检出人体区域，本次融合保留原始服装结果。')
        panels['raw']=overlay(im,raw,PALETTE,alpha)
        panels['fused']=overlay(im,fused,PALETTE,alpha)
        panels['outfit']=draw_boxes(panels['fused'],boxes)
        masks.update(raw_mask=Image.fromarray(raw),fused_mask=Image.fromarray(fused))
        st.subheader('服装解析对照')
        for col,title,k in zip(st.columns(3),['原始分割','保护式融合','叠加检测框'],['raw','fused','outfit']):
            col.image(panels[k],caption=title,use_container_width=True)
        st.caption('分割图例：'+'　'.join(f'<span style="color:{v}">■</span> {ZH[k]}' for k,v in PALETTE.items() if (raw==k).any()),unsafe_allow_html=True)
        choice=st.radio('颜色及面积统计依据',['融合后','原始分割'],horizontal=True)
        rows=analyze(im,fused if choice=='融合后' else raw)
        info.update(statistics=rows,basis=choice,labels=ZH)
        if rows:
            st.subheader('穿搭色卡')
            st.markdown(' '.join(f"""<span style="display:inline-block;border-top:22px solid {r['主色']};padding:6px">{r['类别']} {r['主色']}</span>""" for r in rows),unsafe_allow_html=True)
            st.dataframe(rows,hide_index=True,use_container_width=True)
            st.bar_chart({r['类别']:[r['可见占比%']] for r in rows},stack=False)
            st.caption('占比按全部可见服饰像素计算。色卡来自原图像素，图例颜色只标识类别。')
        else:
            st.info('本次未识别到服饰。')
        if gt.is_file():
            try:
                record=index(gt).get(f.name)
                if not record or src.getexif().get(274,1)!=1:
                    raise ValueError('未匹配到可用标注，请选验证集原图并保留原名。')
                truth=ground_truth(record,original)
                truth=np.asarray(Image.fromarray(truth).resize(im.size,Image.Resampling.NEAREST))
                scores={k:overlap(np.isin(m,[4,5,6,7]),truth) for k,m in [('原始',raw),('融合',fused)]}
                info['scores']=scores
                st.write('衣物前景重叠度（不含配饰）',scores)
                panels['truth']=overlay(im,truth,{1:'#00afbc'},alpha)
                st.image(panels['truth'],caption='标注区域',width=min(360,im.width))
            except (ValueError,KeyError,TypeError,AttributeError) as e:
                st.warning(str(e))
    bundle=io.BytesIO()
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for name,panel in {**panels,**masks}.items():
            buf=io.BytesIO()
            panel.save(buf,format='PNG')
            z.writestr(name+'.png',buf.getvalue())
        z.writestr('details.json',json.dumps(info,ensure_ascii=False,indent=2))
    st.download_button('下载图片与数据 ZIP',bundle.getvalue(),Path(f.name).stem+'_results.zip','application/zip')


if __name__=='__main__':
    run()
