"""Publication figure and optional phone-sized sensitivity animation (FFmpeg)."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import numpy as np
from .demo import ideal_model
from .model import endpoints, integrate

INK='#251f21'; QUIET='#585254'; TEAL='#176b5b'; ORANGE='#a24c1f'; SAND='#f4efec'; RULE='#eae9ea'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.labelcolor':QUIET,
    'xtick.color':QUIET,'ytick.color':QUIET,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':RULE,'svg.hashsalt':'chaos-lab'})


def forecast(csv_path, output):
    with open(csv_path) as f: rows=list(csv.DictReader(f))
    fig=plt.figure(figsize=(5,6.2),facecolor='white')
    fig.text(.1,.93,'CHAOS LAB / PRÉVISIONS SUR MESURES',color=TEAL,size=10,weight='bold')
    fig.text(.1,.808,'Prédire un\ndouble pendule',fontfamily='DejaVu Serif',size=23,linespacing=1.03)
    fig.text(.1,.741,'11,3° à 0,10 s, contre 17,3° à vitesse constante.',size=11,weight='bold')
    ax=fig.add_axes([.17,.285,.74,.415]); styles=[('persistence','Angles figés','#777172',':','^'),
        ('constant_velocity','Vitesse constante',ORANGE,'--','s'),('rigid_body','Modèle physique',TEAL,'-','o')]
    for key,label,color,ls,marker in styles:
        vals=[x for x in rows if x['model']==key]
        ax.plot([float(x['horizon_s']) for x in vals],[float(x['macro_mae_deg']) for x in vals],
            label=label,linestyle=ls,color=color,marker=marker,lw=2,ms=5)
    xx=[.05,.1,.25,.5,1.]; ax.set_xscale('log');ax.set_xticks(xx,['0,05','0,10','0,25','0,50','1,00']);ax.minorticks_off()
    ax.set_ylim(0,100);ax.set_yticks([0,25,50,75,100]);ax.grid(axis='y',color=RULE)
    ax.set_ylabel('Erreur absolue moyenne (°)',fontsize=10);ax.set_xlabel('Temps de prévision (s)',fontsize=10)
    ax.legend(loc='upper left',bbox_to_anchor=(0,-.23),frameon=False,fontsize=9,ncol=1,borderaxespad=0)
    fig.text(.1,.047,'6 essais mis de côté · 532 points de départ\nMoyenne sur les deux bras, puis sur les essais.',size=10,color=QUIET,linespacing=1.45)
    fig.savefig(output,dpi=162);plt.close(fig)


def animated(output):
    dt=.00125; t=np.arange(0,4.0001,.025); steps=np.rint(t/dt).astype(int)
    q=np.array([np.deg2rad(145),np.deg2rad(165),0.,0.]); states=integrate(ideal_model(),np.array([q,q+[np.deg2rad(.1),0,0,0]]),steps,dt)
    elbow,tip=endpoints(states[...,:2]); dist=np.linalg.norm(tip[:,0]-tip[:,1],axis=-1)/1.77
    fig=plt.figure(figsize=(4.5,7.5),facecolor=SAND,dpi=140)
    fig.text(.1,.947,'CHAOS LAB / SIMULATION',size=11,weight='bold',color=TEAL)
    fig.text(.1,.887,'Un départ à 0,1° près',fontfamily='DejaVu Serif',size=23)
    fig.text(.1,.842,'Seul le premier angle de départ change.',size=11,color=QUIET)
    plane=fig.add_axes([.08,.403,.84,.407],facecolor='white'); plane.set(xlim=(-1.87,1.87),ylim=(1.87,-1.87),aspect='equal')
    for s in plane.spines.values(): s.set_visible(False)
    plane.set_xticks([]);plane.set_yticks([]);plane.axhline(0,color=RULE);plane.axvline(0,color=RULE)
    plane.scatter([0],[0],s=16,c=INK,zorder=8)
    a,=plane.plot([],[],'-o',color=TEAL,lw=4,ms=7,zorder=5)
    b,=plane.plot([],[],'--o',color=ORANGE,lw=2,ms=7,mfc='white',zorder=6)
    fig.text(.1,.377,'● Départ A',color=TEAL,size=10,weight='bold');fig.text(.50,.377,'○ Départ B (+0,1°)',color=ORANGE,size=10,weight='bold')
    graph=fig.add_axes([.16,.157,.74,.159],facecolor='white')
    graph.set(xlim=(0,4),ylim=(0,1.1),xticks=[0,1,2,3,4],yticks=[0,.5,1.],yticklabels=['0 %','50 %','100 %'])
    graph.set_xlabel('Temps simulé (s)',size=9);graph.grid(axis='y',color=RULE)
    graph.axhline(.1,color='#887153',lw=1,ls=':')
    fig.text(.1,.337,'Écart entre pointes / longueur totale',size=10,weight='bold')
    curve,=graph.plot([],[],color=TEAL,lw=2)
    now=fig.text(.1,.033,'',size=10,weight='bold');
    fig.text(.1,.068,'Deux modèles idéaux, à grande amplitude.',size=9,color=QUIET)
    def update(k):
        i=max(0,min(k-25,len(t)-1))
        for j,obj in enumerate((a,b)):
            pts=np.vstack(([0,0],elbow[i,j],tip[i,j]));obj.set_data(pts[:,0],pts[:,1]);
        curve.set_data(t[:i+1],dist[:i+1]);
        now.set_text(('Seuil de 10 % franchi à 2,95 s' if t[i]>=2.95 else f'{t[i]:.2f} s  |  {dist[i]*100:.1f} % d’écart').replace('.',','));
        return a,b,curve,now
    anim=FuncAnimation(fig,update,frames=230,interval=25,blit=False)
    anim.save(output,writer=FFMpegWriter(fps=40,codec='libx264',extra_args=['-pix_fmt','yuv420p','-movflags','+faststart','-crf','21']));plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--csv',default='results/forecast_metrics.csv');p.add_argument('--figure',default='docs/forecast.png');p.add_argument('--video');a=p.parse_args()
    forecast(a.csv,a.figure)
    if a.video: animated(a.video)
