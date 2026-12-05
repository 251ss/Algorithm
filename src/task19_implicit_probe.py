"""Frozen-v11 force pilot: small synthetic-only planning evidence, not a held-out test."""
import json, tempfile
from pathlib import Path
import numpy as np
import synth_data as sd
from task15 import ROOT, compile_decoder, decode, input_bytes, replace_once, score

GEOMETRIES=(('1/2',.5,6,5),('1/2',.5,7,6),('1/2',.5,8,7),('1/2',.5,9,8))
SEED=190317
SOURCE=ROOT/'submission/main_v11_candidate.rs'


def implicit(source, amplitude, mode):
    a='    curv: Vec<Lanes>,';source=replace_once(source,a,a+'\n    stiff: Vec<Lanes>,');a='            curv: vec![[0.0; 8]; n],';source=replace_once(source,a,a+'\n            stiff: vec![[0.;WIDTH];n],')
    a='            let use_qam_field = qam_field && (step.qam_msb != 0.0 || step.qam_lsb != 0.0);';source=replace_once(source,a,a+f'\n            let z=t as f32/49.;let imp={amplitude}f32*4.*z*(1.-z);')
    a='                    self.curv[i] = [0.0; 8];';source=replace_once(source,a,a+'\n                    self.stiff[i]=[0.;WIDTH];')
    a='                            let a = &mut self.agg[own];';source=replace_once(source,a,'''                            let stiff=&mut self.stiff[own];
                            for l in 0..WIDTH {let full=excl[l]*self.spins[own][l];let den=1.+step.tau*full;stiff[l]+=lam_tau*(step.tau+step.omega)*(excl[l]/den)*(excl[l]/den);}
'''+a)
    a='accumulate(row, &self.spins, &mut self.agg, &mut self.curv, &mut self.prefix,';source=replace_once(source,a,'accumulate(row, &self.spins, &mut self.agg, &mut self.curv, &mut self.stiff, &mut self.prefix,');a='    prefix: &mut [Lanes],\n    lam_tau:';source=replace_once(source,a,'    stiff: &mut [Lanes],\n'+a)
    a='        *p = array::from_fn(|s| (p[s] * suffix[s]) * factor[s]);';source=replace_once(source,a,'''        if colors[i]==block {for l in 0..WIDTH {let u=(p[l]*suffix[l])/(1.+tau*full[l]);stiff[i][l]+=lam_tau*(tau+omega)*u*u;}}
'''+a)
    a='                        p.mu * y[lane] + p.dt * ((transverse + channel) + check)';src='''                        let z=(p.beta*(x[lane]+p.eta_nag*y[lane])).clamp(-3.,3.);
                        let d=(9.-z*z)/(27.+9.*z*z);let jac=9.*d*d*p.beta;
                        let h=KDIAG*jac*scale*xi_eff[lane]*(1.-gate*s2);
                        let dh=imp*p.dt*h;
                        (p.mu*y[lane]+p.dt*((transverse+channel)+check)-dh*((p.nu-1.)*x[lane]))/(1.+dh)''';src=src.replace('KDIAG','self.stiff[i][lane]' if mode=='exact' else 'curv[lane]');return replace_once(source,a,src)

def main():
    raw=SOURCE.read_text(encoding='utf8'); methods={'rad05':(.5,'radial','mid'),'rad1':(1.,'radial','mid'),'rad2':(2.,'radial','mid'),'match1':(1.,'matched','mid'),'rad1early':(1.,'radial','early'),'facet025':(.25,'facet','late'),'facet050':(.5,'facet','late')}
    imp={'imp03':(.3,'exact'),'imp1':(1.,'exact'),'imp3':(3.,'exact'),'sur1':(1.,'proxy')}
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);exes={'v11':compile_decoder(d,'v11',path=SOURCE),**{k:compile_decoder(d,k,source=implicit(raw,*v)) for k,v in imp.items()}}
        for ri,(_,rate,rw,degree) in enumerate(GEOMETRIES):
          for si,snr in enumerate((6.75,7.375),1):
            seed=np.random.SeedSequence([SEED,1296,ri,si,0]);n=1296;k=648;B=192
            b=sd.sample_batch(n,rate,500,snr,np.random.default_rng(seed),degree,False)
            meta=dict(rw=rw,snr=snr,b=B,n=n,k=k)
            b={**b,'B':B,'llr':b['llr'][:B],'codewords':b['codewords'][:B]};input_=input_bytes(b);row=meta.copy()
            for name,exe in exes.items():
                pred,elapsed=decode(exe,input_,(B,n));row[name]=score(pred,b['codewords'],k,elapsed)
            print(meta['rw'],meta['snr'],[(m,round(row[m]['score']-row['v11']['score'],3)) for m in imp],flush=True);rows.append(row)
    (ROOT/'weights/task19_implicit_probe.json').write_text(json.dumps(dict(seed=SEED,scope='exploratory, regular graphs only, one length and two SNR per geometry',methods=imp,rows=rows),indent=2)+'\n',encoding='utf8')

if __name__=='__main__':main()
