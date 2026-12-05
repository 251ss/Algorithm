"""Planning only: frozen v10 and a codeword-zero channel potential on synthetic H=[P|I]."""
from task15 import ARCHIVE, replace_once


def source_v10(a):
    src=ARCHIVE.read_text(encoding='utf-8'); anchor='        for step in &schedule.steps {'
    # Fixed checks are topology preparation, not per-frame repair; this pilot's data are systematic.
    src=replace_once(src,anchor,'''        let n=graph.col_deg.len(); let k=n-graph.row_w.len();
        let mut gf=vec![[0f32;WIDTH];n];
'''+anchor)
    anchor='            let use_qam_field = qam_field && (step.qam_msb != 0.0 || step.qam_lsb != 0.0);'
    src=replace_once(src,anchor,'''            gf.fill([0.;WIDTH]);
            for (m,row) in graph.rows().enumerate(){
                let p=k+m; let info=&row[..row.len()-1]; let mut pre=[1f32;WIDTH];
                for (j,&col) in info.iter().enumerate(){self.prefix[j]=pre;pre=array::from_fn(|l|pre[l]*self.spins[col][l]);}
                let mut suf=self.r[p];
                for (j,&col) in info.iter().enumerate().rev(){let agg=&mut gf[col];*agg=array::from_fn(|l|agg[l]+suf[l]*self.prefix[j][l]);suf=array::from_fn(|l|suf[l]*self.spins[col][l]);}
                gf[p]=self.r[p].map(|x|-x);
            }
'''+anchor)
    anchor='                    let field = if use_qam_field { self.channel_field[i] } else { self.r[i] };'
    src=replace_once(src,anchor,anchor+f'\n                    let field:Lanes=array::from_fn(|l|field[l]+({a}f32)*gf[i][l]);');return src


def intervention(eta,target):
    s=ARCHIVE.read_text(encoding='utf8');rep=lambda a,b:replace_once(s,a,b)
    a='    channel_field: Vec<Lanes>,';s=rep(a,a+'\n    correction: Vec<Lanes>, m_ch: Vec<Lanes>,');a='            channel_field: vec![[0.0; 8]; n],';s=rep(a,a+'\n            correction:vec![[0.;WIDTH];n],m_ch:vec![[0.;WIDTH];n],')
    a='            for (r, &v) in self.r.iter_mut().zip(word) { r[lane] = v / rms; }';s=rep(a,a+'\n            for (m,&v) in self.m_ch.iter_mut().zip(word){m[lane]=(v*0.5).tanh();}');
    a='    let plans = make_plans(&graph, &raw, low.as_ref(), snr, mode, qam_var);';s=rep(a,a+'\n    let qam_var=qam_variance(n,snr);') # archived block/plan choice first, force physics input only
    a='        for step in &schedule.steps {';s=rep(a,'        for (t,step) in schedule.steps.iter().enumerate() {');
    a='            for &b in &blocks.order {';new='''            for (j,&u) in self.qam_u.iter().enumerate(){let i=j*2;
                for v in [i,i+1]{let other=v^1;self.correction[v]=array::from_fn(|l|{if !qam_valid[l]{return 0.;}
                    let old=if use_qam_field{self.channel_field[v][l]}else{self.r[v][l]};
                    let target=TARGET;
                    (ETA*(t as f32/49.0))*(target-old)
                });}}
'''; target_expr={'center':'self.r[v][l]+2.*u[l]*(self.spins[other][l]-self.m_ch[other][l])','joint':'if v==i {2.*(2.+self.spins[other][l])*u[l]} else {2.*(u[l]*self.spins[other][l]+bias[l])}'}[target];s=rep(a,new.replace('TARGET',target_expr).replace('ETA',f'({eta}f32)')+a)
    a='                    let field = if use_qam_field { self.channel_field[i] } else { self.r[i] };';s=rep(a,a+'\n                    let field:Lanes=array::from_fn(|l|field[l]+self.correction[i][l]);');return s



def v11_centered(source, eta=.25):
    s=source
    def patch(a,b):
        nonlocal s
        s=replace_once(s,a,b)
    a='    eps_raw: Vec<Lanes>,';patch(a,a+'\n    planning_m: Vec<Lanes>,');a=next(l for l in s.splitlines() if 'eps_raw: vec!' in l);patch(a,a+'\n            planning_m:vec![[0.;WIDTH];n],');a=next(l for l in s.splitlines() if 'for (r, &v) in self.r.iter_mut().zip(word)' in l);patch(a,a+'\n            for (m,&v) in self.planning_m.iter_mut().zip(word){m[lane]=(v*0.5).tanh();}');a='    let plans = make_plans(&graph, &raw, low.as_ref(), snr, mode, qam_var);';patch(a,a+'\n    let qam_var=qam_variance(n,snr);');a='                    } else { r_eff };';patch(a,a+('\n                    let field:Lanes=array::from_fn(|l| if qam_valid[l] { let target=r_eff[l]+2.*self.qam_u[i/2][l]*(self.spins[i^1][l]-self.planning_m[i^1][l]);field[l]+(ETA*(t as f32/49.0))*(target-field[l]) } else {field[l]});').replace('ETA',f'{eta}f32'));return s

# Reusable source interventions used in the review; no training or automatic replay.
# Panel: task15.cases(180300,(1296,),geometries) in this exact order, regular only;
# keep middle and upper quartile SNR and slice the first 192 generated words, not first generating B=192.
GEOMETRIES=(('1/2',.5,6,5),('1/2',.5,8,7),('2/3',2/3,5,2),('2/3',2/3,7,3),('3/4',.75,7,2))
