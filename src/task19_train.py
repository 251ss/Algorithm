"""Task 19 offline train and the one mandated, shared-input audit."""
import ctypes as ct
import math
from pathlib import Path
import time

import numpy as np
import torch

from task19 import ROOT, BUILD, TRAIN, DESIGN, dump

STEPS=50
N_UPDATES=256
LIMITS=((.01,1.),(.1,8.),(.05,4.))


class CudaLayer:
    """NVRTC and driver bindings using CUDA libraries already bundled with this PyTorch."""
    def __init__(self):
        torch.empty(1, device='cuda')  # Initialize the primary context on this thread.
        lib=Path(torch.__file__).parent/'lib'
        rtc=ct.CDLL(str(lib/'nvrtc64_120_0.dll'))
        driver=ct.WinDLL('nvcuda.dll')
        i,p,s=ct.c_int,ct.c_void_p,ct.c_size_t
        char=ct.c_char_p
        ip,pp=ct.POINTER(i),ct.POINTER(p)

        def bind(dll,name,*types):
            f=getattr(dll,name)
            f.argtypes=types
            f.restype=i
            def call(*args):
                err=f(*args)
                if err:
                    raise RuntimeError(f'{name}: {err}')
            return call

        create=bind(rtc,'nvrtcCreateProgram',pp,char,char,i,p,p)
        rtc.nvrtcCompileProgram.argtypes=[p,i,ct.POINTER(char)]
        rtc.nvrtcCompileProgram.restype=i
        ptx_size=bind(rtc,'nvrtcGetPTXSize',p,ct.POINTER(s))
        get_ptx=bind(rtc,'nvrtcGetPTX',p,p)
        load=bind(driver,'cuModuleLoadData',pp,p)
        get_func=bind(driver,'cuModuleGetFunction',pp,p,char)
        attr=bind(driver,'cuFuncSetAttribute',p,i,i)
        self.launch=bind(driver,'cuLaunchKernel',p,*(ct.c_uint,)*7,p,pp,p)
        prog,module=p(),p()
        create(ct.byref(prog),(ROOT/'src/task19_train.cu').read_bytes(),b'task19.cu',0,None,None)
        arch=''.join(map(str,torch.cuda.get_device_capability()))
        options=(char*3)(f'--gpu-architecture=compute_{arch}'.encode(),b'--std=c++17',b'--fmad=false')
        status=rtc.nvrtcCompileProgram(prog,len(options),options)
        if status:
            length=s()
            bind(rtc,'nvrtcGetProgramLogSize',p,ct.POINTER(s))(prog,ct.byref(length))
            log=ct.create_string_buffer(length.value)
            bind(rtc,'nvrtcGetProgramLog',p,p)(prog,log)
            raise RuntimeError(log.value.decode())
        length=s()
        ptx_size(prog,ct.byref(length))
        ptx=ct.create_string_buffer(length.value)
        get_ptx(prog,ptx)
        load(ct.byref(module),ptx)
        bind(rtc,'nvrtcDestroyProgram',pp)(ct.byref(prog))
        self.forward,self.backward=p(),p()
        get_func(ct.byref(self.forward),module,b'forward_step')
        get_func(ct.byref(self.backward),module,b'backward_step')
        attr(self.backward,8,65536)  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES

    def step(self, fn, words, shared, stream, *args):
        buf=(ct.c_void_p*len(args))(*(ct.addressof(a) for a in args))
        self.launch(fn,words,1,1,128,1,1,shared,stream,buf,None)


class Unroll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, layer, x, r, table, *graph):
        b,slots,n=x.shape
        m,e=len(graph[0])-1,len(graph[1])
        track=torch.empty((STEPS+1,b,slots,n),device=x.device,dtype=x.dtype)
        track[0].copy_(x)
        stream=torch.cuda.current_stream().cuda_stream
        ptr=ct.c_void_p
        common=[ptr(a.data_ptr()) for a in (*graph,r)]
        for t in range(STEPS):
            layer.step(layer.forward,b*slots,4*(n+e),stream,*map(ct.c_int,(n,m,e,t)),*common,
                       ptr(table[t].data_ptr()),ptr(track[t].data_ptr()),ptr(track[t+1].data_ptr()))
        ctx.save_for_backward(r,table,track,*graph)
        ctx.layer=layer
        return track[-1]

    @staticmethod
    def backward(ctx, g):
        r,table,track,*graph=ctx.saved_tensors
        b,slots,n=g.shape
        m,e=len(graph[0])-1,len(graph[1])
        g=g.clone(memory_format=torch.contiguous_format)
        dest=torch.empty_like(g)
        grads=torch.empty((STEPS,b,slots,3),device=g.device,dtype=g.dtype)
        stream=torch.cuda.current_stream().cuda_stream
        ptr=ct.c_void_p
        common=[ptr(a.data_ptr()) for a in (*graph,r)]
        for t in reversed(range(STEPS)):
            ctx.layer.step(ctx.layer.backward,b*slots,8*(n+e),stream,*map(ct.c_int,(n,m,e,t)),*common,
                           ptr(table[t].data_ptr()),ptr(track[t].data_ptr()),ptr(g.data_ptr()),ptr(dest.data_ptr()),
                           ptr(grads[t].data_ptr()))
            g,dest=dest,g
        beta=torch.cat([grads[:,:,:,0].sum(1),grads[:,:,:,1:].sum((1,2))],dim=1)
        return None,g,None,beta,None,None,None,None


def sparse(packed,n):
    degree=np.count_nonzero(packed<n,axis=1)
    assert int(degree.max())<=9
    rc=packed[packed<n]
    rp=np.r_[0,np.cumsum(degree)]
    cp=np.r_[0,np.cumsum(np.bincount(rc,minlength=n))]
    ce=np.argsort(rc,kind='stable')
    return tuple(torch.as_tensor(x,dtype=torch.int32,device='cuda') for x in (rp,rc,cp,ce))


def anchor_interpolation(times,device):
    eye=np.eye(len(times))
    mat=np.stack([np.interp(np.arange(STEPS),times,p) for p in eye],axis=1)
    return torch.as_tensor(mat,dtype=torch.float32,device=device)


class Arm:
    def __init__(self, special):
        self.common=torch.nn.Parameter(torch.tensor([[math.log(.15)]*4,[0.]*4,[0.]*4],device='cuda'))
        self.extra=torch.nn.Parameter(torch.tensor([[.05,.05],[-.05,-.05]],device='cuda')) if special else None
        self.a=anchor_interpolation((0,16,32,49),'cuda')
        self.d=anchor_interpolation((0,24,49),'cuda')[:,1:]
        self.parameters=[self.common]+([self.extra] if special else [])
        self.optimizer=torch.optim.Adam(self.parameters,lr=.01)

    def table(self):
        sched=(self.a@self.common.T).exp()
        eta=sched[:,:1]
        if self.extra is None:
            steps=eta.expand(-1,6)
        else:
            steps=torch.cat((eta.expand(-1,4),eta*(self.d@self.extra.T).exp()),dim=1)
        return torch.cat((steps,sched[:,1:]),dim=1).contiguous()

    def update(self):
        torch.nn.utils.clip_grad_norm_(self.parameters,1.,error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            for row,(lo,hi) in zip(self.common,LIMITS,strict=True):
                row.clamp_(math.log(lo),math.log(hi))
            if self.extra is not None:
                self.extra.clamp_(-.35,.35)


def energy(x,r,packed,t,table):
    n=x.shape[-1]
    q=(t+1)/50
    a=math.pi/2*x.tanh()
    s,c=a.sin(),a.cos()
    spin=torch.cat((s,torch.ones_like(s[...,:1])),dim=-1)
    p=spin[...,packed].prod(dim=-1)
    return q*(-(r[:,None]*s).sum(-1)+table[t,6]*.5*(1-p).sum(-1))-(1-q)*table[t,7]*c.sum(-1)


def analytic_force(x,r,packed,t,table):
    a=math.pi/2*x.tanh()
    s,c=a.sin(),a.cos()
    ext=torch.cat((s,torch.ones_like(s[...,:1])),dim=-1)
    values=ext[...,packed]
    left=torch.cat((torch.ones_like(values[...,:1]),values[...,:-1].cumprod(-1)),dim=-1)
    right=torch.cat((values[...,1:].flip((-1,)).cumprod(-1).flip((-1,)),torch.ones_like(values[...,:1])),dim=-1)
    n=x.shape[-1]
    valid=packed.ravel()<n
    idx=packed.ravel()[valid].expand(*x.shape[:-1],-1)
    checks=torch.zeros_like(x).scatter_add(-1,idx,(left*right).flatten(-2)[...,valid])
    q=(t+1)/50
    return (math.pi/2*(1-x.tanh().square()))*(q*c*(r[:,None]+table[t,6]*.5*checks)-(1-q)*table[t,7]*s)


def audit(panel, layer, table_np):
    # One four-frame, N=12 half-rate topology: includes a zero LLR, and nonzero- and zero-spin rows at t=0.
    n=12
    packed=np.asarray([[0,1,2,3,6],[1,2,3,4,7],[2,3,4,5,8],[0,3,4,5,9],
                       [0,1,4,5,10],[0,1,2,5,11]],np.int32)
    llr=np.random.default_rng(191500).normal(size=(4,n)).astype(np.float32)
    llr[0,0]=0.
    case=(dict(snr=7.0),packed,llr,None)
    r,x=panel.initial(llr)
    import torch as th
    ref_table=th.tensor(table_np,dtype=th.float64,requires_grad=True)
    ref_r=th.tensor(r,dtype=th.float64)
    ref_x=th.tensor(x,dtype=th.float64,requires_grad=True)
    ix=th.as_tensor(packed,dtype=th.long)
    t=0
    check=analytic_force(ref_x,ref_r,ix,t,ref_table)
    derivative,=th.autograd.grad(energy(ref_x,ref_r,ix,t,ref_table).sum(),ref_x)
    force_err=(check+derivative).abs().max().item()
    assert force_err<1e-12 and x[0,0,0]==0 and np.all(x[0,0,packed[1]]!=0)
    z=ref_x
    for t in range(STEPS):
        z=z+ref_table[t,:6][None,:,None]*analytic_force(z,ref_r,ix,t,ref_table)
    expected_table,expected_x=th.autograd.grad((z.square()).mean(),(ref_table,ref_x))
    graph=sparse(packed,n)
    cuda_table=th.tensor(table_np,device='cuda',requires_grad=True)
    cuda_x=th.tensor(x,device='cuda',requires_grad=True)
    cuda=Unroll.apply(layer,cuda_x,th.tensor(r,device='cuda'),cuda_table,*graph)
    gpu_table,gpu_x=th.autograd.grad(cuda.square().mean(),(cuda_table,cuda_x))
    table_err=float((gpu_table.cpu()-expected_table).abs().max())
    x_err=float((gpu_x.cpu()-expected_x).abs().max())
    th.testing.assert_close(gpu_table.cpu().double(),expected_table,atol=2e-6,rtol=2e-4)
    th.testing.assert_close(gpu_x.cpu().double(),expected_x,atol=2e-6,rtol=2e-4)
    python_ends=np.ascontiguousarray((z.detach().numpy()<0).astype(np.uint8))
    gpu_ends=np.ascontiguousarray(cuda.detach().lt(0).byte().cpu().numpy())
    ids,ends,out,_,counts,_=panel.decode(case,table_np,audit=True)
    py_ids,*_=panel.decode(case,supplied=python_ends)
    py_out=python_ends[np.arange(len(x)),py_ids]
    assert np.all(counts[:,:7]==1) and np.all(counts[:,7:]==50)
    assert np.array_equal(out,ends[np.arange(len(x)),ids])
    evidence=dict(n=n,frames=len(x),force_max_abs_error=force_err,cuda_table_gradient_max_abs_error=table_err,
                  cuda_state_gradient_max_abs_error=x_err,init_per_frame=counts[:,:6].tolist(),
                  writes_per_slot_node=[int(counts[:,7:].min()),int(counts[:,7:].max())],
                  total_node_writes=int(counts[:,7:].sum()),winner_calls_per_frame=counts[:,6].tolist(),
                  exact_full_word=True,winner_ids=ids.tolist(),nonzero_specialization=True,
                  python_rust_terminal_bits=int(np.count_nonzero(python_ends!=ends)),
                  python_rust_selected_ids=int(np.count_nonzero(py_ids!=ids)),
                  python_rust_output_bits=int(np.count_nonzero(py_out!=out)),
                  cuda_rust_terminal_bits=int(np.count_nonzero(gpu_ends!=ends)))
    assert not any(evidence[k] for k in ('python_rust_terminal_bits','python_rust_selected_ids','python_rust_output_bits','cuda_rust_terminal_bits'))
    dump(BUILD/'audit.json',evidence)
    print('audit',evidence,flush=True)


def train(panel,params_path):
    start=time.perf_counter()
    layer=CudaLayer()
    arms={name:Arm(name=='B') for name in ('A','B')}
    audit(panel,layer,arms['B'].table().detach().cpu().numpy())
    ledger={name:[] for name in arms}
    for step in range(N_UPDATES):
        n=(648,1296)[step%2]
        # Each 16 consecutive updates of one N visits all 32 cells once; unique H/noise every visit.
        groups=[DESIGN[(step//2*2+j)%len(DESIGN)] for j in range(2)]
        batches=[]
        for j,(rw,(_,snr),perturb) in enumerate(groups):
            # The ordinal selects a fresh graph and channel stream every iteration.
            case=panel.case(TRAIN,step*2+j,n,rw,snr,perturb,96)
            _,packed,llr,truth=case
            r,x=panel.initial(llr)
            batches.append((case,torch.from_numpy(x).cuda(),torch.from_numpy(r).cuda(),sparse(packed,n),
                            1.-2.*torch.as_tensor(truth,device='cuda',dtype=torch.float32)))
        for name,arm in arms.items():
            arm.optimizer.zero_grad(set_to_none=True)
            table=arm.table()
            losses=[]
            for case,x,r,graph,target in batches:
                final=Unroll.apply(layer,x,r,table,*graph)
                with torch.no_grad():
                    supplied=final.lt(0).byte().cpu().numpy()
                    idx,*_=panel.decode(case,supplied=supplied)
                    idx=torch.as_tensor(idx,device='cuda',dtype=torch.long)
                # Truth first enters here, after hard selection. Equal H weighting.
                spin=(math.pi/2*final[:,:,:n//2].tanh()).sin()
                soft=torch.sigmoid(-8.*target[:,None]*spin)
                eps=.5/(len(x)*(n//2))
                losses.append((soft[torch.arange(len(x),device='cuda'),idx].mean()+eps).log()
                              +.1*(soft.mean()+eps).log())
            loss=torch.stack(losses).mean()
            loss.backward()
            arm.update()
            val=float(loss.detach())
            assert math.isfinite(val)
            ledger[name].append(val)
        if step==0 or (step+1)%16==0:
            print('update',step+1,{a:round(v[-1],6) for a,v in ledger.items()},round(time.perf_counter()-start,1),flush=True)
    results={name:dict(updates=len(ledger[name]),common_log=arm.common.detach().cpu().tolist(),
                       delta=arm.extra.detach().cpu().tolist() if arm.extra is not None else None,
                       table=arm.table().detach().cpu().tolist(),loss=ledger[name]) for name,arm in arms.items()}
    dump(params_path,dict(seed=TRAIN,arms=results,training_seconds=time.perf_counter()-start,
                          device=torch.cuda.get_device_name(),torch_version=torch.__version__))
