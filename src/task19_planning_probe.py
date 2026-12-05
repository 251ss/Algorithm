"""Frozen-v11 force pilot: small synthetic-only planning evidence, not a held-out test."""
import json, tempfile
from pathlib import Path
import numpy as np
import synth_data as sd
from task15 import ROOT, compile_decoder, decode, input_bytes, replace_once, score

GEOMETRIES=(('1/2',.5,6,5),('1/2',.5,7,6),('1/2',.5,8,7),('1/2',.5,9,8))
SEED=190317
SOURCE=ROOT/'submission/main_v11_candidate.rs'


def intervene(source, power, kind, profile='mid'):
    weight = {'mid':'4.*z*(1.-z)', 'early':'(1.-z)*(1.-z)', 'const':'1.', 'late':'z*z'}[profile]
    a='            let use_qam_field = qam_field && (step.qam_msb != 0.0 || step.qam_lsb != 0.0);'
    source=replace_once(source,a,a+f'\n            let z=t as f32 /49.; let power=({power}f32)*({weight});')
    a='                for entry in rows {'
    source=replace_once(source,a,'''                if power!=0. {
                for entry in rows {
                    let rr=match entry {BlockRow::Single{row,..}=>*row,BlockRow::Multi{row,..}=>*row};
                    let row=&graph.row_cols[graph.row_ptr[rr]..graph.row_ptr[rr+1]];
                    radial_accum(row,&self.spins,&mut self.agg,&mut self.curv,&mut self.prefix,step.lam_tau_by_weight[row.len()],step.tau,step.omega,b,&blocks.colors,power,MATCHED);
                }
                } else {
'''.replace('MATCHED',str({'radial':0,'matched':1,'facet':2}[kind]))+a)
    a='                for &i in nodes {\n                    let (x, y, s_bar)'
    source=replace_once(source,a,'                }\n'+a)
    return source+"""
#[inline(always)]
fn radial_accum(row:&[usize], spins:&[Lanes], agg:&mut[Lanes], curv:&mut[Lanes], work:&mut[Lanes], lt:f32, tau:f32, omega:f32, block:usize, colors:&[usize], a:f32, kind:u8){
    let w=row.len() as f32; let t=&mut work[..row.len()]; let mut prod=[1.;WIDTH];let mut ss=[0.;WIDTH];
    for (&i,t) in row.iter().zip(t.iter_mut()){*t=prod;prod=array::from_fn(|l|prod[l]*spins[i][l]);ss=array::from_fn(|l|ss[l]+spins[i][l]*spins[i][l]);}
    let eps=0.25f32; let power=a.min(w-1.); let ds:Lanes=ss.map(|x|eps+x/w);
    let scale:Lanes=ds.map(|x|((1.+eps)/x).powf(0.5*power));
    let q:Lanes=array::from_fn(|l|if kind==1 {prod[l]} else {prod[l]*scale[l]});
    let rm:Lanes=q.map(|x|lt*(1.-omega*x)/(1.+tau*x));
    let mut facet = [0.;WIDTH]; let mut low = [usize::MAX;WIDTH];
    if kind==2 {
        for l in 0..WIDTH {
            let mut total=0.; let mut lo=f32::INFINITY; let mut odd=false;
            for &i in row{let v=spins[i][l];let ab=v.abs();total+=ab;odd^=v<0.;if ab<lo {lo=ab;low[l]=i;}}
            if odd {low[l]=usize::MAX;} else {total-=2.*lo;}
            facet[l]=(total-(w-2.)).max(0.)*0.5;
        }
    }
    let mut suf=[1.;WIDTH];
    for (&i,p) in row.iter().zip(t.iter_mut()).rev(){*p=array::from_fn(|l|{let term=p[l]*suf[l];let val=if kind==1 {term} else {term-(power*prod[l]*spins[i][l])/(w*ds[l])};if kind==2 {let h=if (spins[i][l]<0.)^(low[l]==i){-1.}else{1.};(1.-a)*(term*lt*(1.-omega*prod[l])/(1.+tau*prod[l]))-a*lt*facet[l]*h} else {(scale[l]*val)*rm[l]}});suf=array::from_fn(|l|suf[l]*spins[i][l]);}
    for (&i,p) in row.iter().zip(t.iter()){if colors[i]==block{agg[i]=array::from_fn(|l|agg[i][l]+p[l]);curv[i]=array::from_fn(|l|curv[i][l]+p[l]*p[l]);}}
}
"""


def main():
    raw=SOURCE.read_text(encoding='utf8'); methods={'rad05':(.5,'radial','mid'),'rad1':(1.,'radial','mid'),'rad2':(2.,'radial','mid'),'match1':(1.,'matched','mid'),'rad1early':(1.,'radial','early'),'facet025':(.25,'facet','late'),'facet050':(.5,'facet','late')}
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);exes={'v11':compile_decoder(d,'v11',path=SOURCE),**{k:compile_decoder(d,k,source=intervene(raw,*v)) for k,v in methods.items()}}
        for ri,(_,rate,rw,degree) in enumerate(GEOMETRIES):
          for si,snr in enumerate((6.75,7.375),1):
            seed=np.random.SeedSequence([SEED,1296,ri,si,0]);n=1296;k=648;B=192
            b=sd.sample_batch(n,rate,500,snr,np.random.default_rng(seed),degree,False)
            meta=dict(rw=rw,snr=snr,b=B,n=n,k=k)
            b={**b,'B':B,'llr':b['llr'][:B],'codewords':b['codewords'][:B]};input_=input_bytes(b);row=meta.copy()
            for name,exe in exes.items():
                pred,elapsed=decode(exe,input_,(B,n));row[name]=score(pred,b['codewords'],k,elapsed)
            print(meta['rw'],meta['snr'],[(m,round(row[m]['score']-row['v11']['score'],3)) for m in methods],flush=True);rows.append(row)
    (ROOT/'weights/task19_planning_probe.json').write_text(json.dumps(dict(seed=SEED,scope='exploratory, regular graphs only, one length and two SNR per geometry',methods=methods,rows=rows),indent=2)+'\n',encoding='utf8')

if __name__=='__main__':main()
