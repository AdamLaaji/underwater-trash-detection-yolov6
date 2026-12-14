"""Rebuild charts from CSV, or pass an extracted archive directory to refresh the CSV."""
from pathlib import Path
import re,sys
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
csv = ROOT/'results/epochs.csv'

def extract(folder):
    rows = []
    for run in (3,30):
        log = (folder/f'{run}_epochs/train.log').read_text()
        losses = {}
        for match in re.findall(r'(?m)^\s*(\d+)/\d+\s+([\d.e+-]+)\s+([\d.]+)\s+[\d.]+\s+([\d.]+):\s+100%.*710/710',log):
            losses[int(match[0])] = list(map(float,match[1:]))
        ap = re.findall(r'Average Precision .*?maxDets=100 \] = ([\d.]+)',log)
        scores = re.findall(r'Epoch: (\d+) .*?0.5: ([\d.]+).*?0.95: ([\d.]+)',log)
        assert len(ap)==6*run and len(scores)==len(losses)==run
        for i,(epoch,a,b) in enumerate(scores):
            assert i==int(epoch)
            rows.append([run,i+1,*losses[i],float(a),float(b),*map(float,ap[6*i+2:6*i+6])])
    pd.DataFrame(rows,columns='run epoch lr iou_loss cls_loss AP50 AP AP75 small medium large'.split()).to_csv(csv,index=False)

def plot(df):
    blue,orange,ink='#086c83','#c84d24','#152c44'
    plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
    long=df[df.run==30]
    for ax,col,title in zip(axes.flat,['AP50','AP','iou_loss','cls_loss'],['Validation mAP@50 (%)','Validation mAP@50–95 (%)','Training IoU loss','Training classification loss']):
        y=long[col]*(100 if col.startswith('AP') else 1)
        ax.plot(long.epoch,y,color=blue,lw=2.3)
        ax.scatter(30,y.iloc[-1],color=orange,zorder=3)
        ax.text(30.8,y.iloc[-1],f'{y.iloc[-1]:.3g}',va='center',color=orange,weight='bold')
        ax.set(title=title,xlabel='Epoch',xlim=(1,35),xticks=[1,5,10,15,20,25,30])
        ax.grid(axis='y',alpha=.25)
    fig.savefig(ROOT/'assets/learning.png',dpi=150)
    fig,ax=plt.subplots(figsize=(10,3.8),layout='constrained')
    for run,offset,color in [(3,-.18,orange),(30,.18,blue)]:
        row=df[df.run==run].iloc[-1]
        bars=ax.bar([i+offset for i in range(5)],row[['AP50','AP','small','medium','large']]*100,width=.35,color=color,label=f'{run} epochs')
        ax.bar_label(bars,fmt='%.1f',padding=3)
    ax.set(xticks=range(5),xticklabels=['mAP@50','mAP@50–95','Small','Medium','Large'],ylim=(0,75),ylabel='Validation AP (%)')
    ax.legend(frameon=False,ncol=2)
    ax.set_title('Final epoch of each run  /  Size groups use IoU 0.50–0.95',loc='left',weight='bold')
    fig.savefig(ROOT/'assets/comparison.png',dpi=150)

if __name__=='__main__':
    if len(sys.argv)>1:
        extract(Path(sys.argv[1]))
    plot(pd.read_csv(csv))
