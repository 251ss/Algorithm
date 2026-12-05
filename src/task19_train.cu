// Training only: synchronous forward + VJP of the same node update as the Rust panel.
// One block per frame/slot. Edge temporaries are overwritten every step.
constexpr int BLOCK = 128, RW_MAX = 9;
constexpr float HALF_PI = 1.57079632679489661923f;

__device__ void spins(float x, float &u, float &s, float &c, float &w) {
    u = tanhf(x);
    sincosf(HALF_PI*u, &s, &c);
    w = HALF_PI*(1-u*u);
}

template<bool VJP>
__device__ void row_products(int m, const int* rowp, const int* rowc,
        const float* s, const float* a, float* Q, float* dQ) {
    for (int row=threadIdx.x; row<m; row+=BLOCK) {
        const int first=rowp[row], len=rowp[row+1]-first;
        float p[RW_MAX], dp[RW_MAX], v[RW_MAX], dv[RW_MAX];
        float full=1, dfull=0;
        for (int j=0; j<len; ++j) {
            const int i=rowc[first+j];
            v[j]=s[i]; p[j]=full;
            if (VJP) { dv[j]=a[i]; dp[j]=dfull; dfull=dfull*v[j]+full*dv[j]; }
            full*=v[j];
        }
        float tail=1, dtail=0;
        for (int j=len-1; j>=0; --j) {
            Q[first+j]=p[j]*tail;
            if (VJP) { dQ[first+j]=dp[j]*tail+p[j]*dtail; dtail=dtail*v[j]+tail*dv[j]; }
            tail*=v[j];
        }
    }
}

extern "C" __global__ void forward_step(int n,int m,int e,int t,const int* rp,const int* rc,
        const int* cp,const int* ce,const float* r,const float* param,const float* x,float* next) {
    extern __shared__ float mem[];
    float *s=mem, *Q=s+n;
    const int word=blockIdx.x;
    x+=word*n; next+=word*n; r+=(word/6)*n;
    const float q=(t+1)/50.f, eta=param[word%6], lam=param[6]*.5f, gam=(1-q)*param[7];
    for (int i=threadIdx.x; i<n; i+=BLOCK) {
        float u,si,c,w;
        spins(x[i],u,si,c,w);
        s[i]=si;
    }
    __syncthreads();
    row_products<false>(m,rp,rc,s,nullptr,Q,nullptr);
    __syncthreads();
    for (int i=threadIdx.x; i<n; i+=BLOCK) {
        float sum=0;
        for (int j=cp[i]; j<cp[i+1]; ++j) sum+=Q[ce[j]];
        float u,si,c,w;
        spins(x[i],u,si,c,w);
        next[i]=x[i]+eta*(w*(q*c*(r[i]+lam*sum)-gam*si));
    }
}

extern "C" __global__ void backward_step(int n,int m,int e,int t,const int* rp,const int* rc,
        const int* cp,const int* ce,const float* r,const float* param,const float* x,
        const float* up,float* down,float* dp) {
    extern __shared__ float mem[];
    float *s=mem, *a=s+n, *Q=a+n, *dQ=Q+e;
    const int word=blockIdx.x;
    x+=word*n; up+=word*n; down+=word*n; r+=(word/6)*n;
    const float q=(t+1)/50.f, eta=param[word%6], lam=param[6]*.5f, gam=(1-q)*param[7];
    for (int i=threadIdx.x; i<n; i+=BLOCK) {
        float u,si,c,w;
        spins(x[i],u,si,c,w);
        s[i]=si;
        // Direction in spin coordinates for the row-product Hessian-vector product.
        a[i]=up[i]*eta*q*lam*(w*c);
    }
    __syncthreads();
    row_products<true>(m,rp,rc,s,a,Q,dQ);
    __syncthreads();
    float egrad=0,lgrad=0,ggrad=0;
    for (int i=threadIdx.x; i<n; i+=BLOCK) {
        float sum=0, dsum=0;
        for (int j=cp[i]; j<cp[i+1]; ++j) { sum+=Q[ce[j]]; dsum+=dQ[ce[j]]; }
        float u,si,c,w;
        spins(x[i],u,si,c,w);
        const float dw=-2*u*w, ds=w*c, d2s=dw*c-w*w*si, d2c=-dw*si-w*w*c;
        const float field=r[i]+lam*sum;
        down[i]=up[i]+up[i]*eta*(q*d2s*field+gam*d2c)+ds*dsum;
        egrad+=up[i]*(w*(q*c*field-gam*si));
        lgrad+=up[i]*eta*q*ds*.5f*sum;
        ggrad-=up[i]*eta*(1-q)*w*si;
    }
    __shared__ float red[3][BLOCK/32];
    for (int off=16; off>0; off/=2) {
        egrad+=__shfl_down_sync(0xffffffff,egrad,off);
        lgrad+=__shfl_down_sync(0xffffffff,lgrad,off);
        ggrad+=__shfl_down_sync(0xffffffff,ggrad,off);
    }
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    if (!lane) { red[0][warp]=egrad; red[1][warp]=lgrad; red[2][warp]=ggrad; }
    __syncthreads();
    if (threadIdx.x<3) {
        const int c=threadIdx.x;
        dp[word*3+c]=red[c][0]+red[c][1]+red[c][2]+red[c][3];
    }
}
