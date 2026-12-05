// Experimental deterministic V11 sparse virtual-grid renderer.
// No change to TCH formula, normalization window, or accumulation order.
// Built through NVRTC, using the installed CUDA Toolkit and PyTorch context.
#define PI 3.141592653589793238462643383279502884
#define LN2 0.693147180559945309417232121458176568
#ifdef FAST_FP32
typedef float K;
__device__ K kexp(K x){return expf(x);}
#else
typedef double K;
__device__ K kexp(K x){return exp(x);}
#endif

extern "C" __global__ void geometry(
    const double* packed,const int* row,const int peaks,
    const double axis0,const double step,const double u,const double v,
    const double scherrer,const double wave,const double truncate,
    const int use_size,const int use_strain,
    int* first,int* last,double* fwhm,double* eta,long long* lengths,
    int* maxrad,int* invalid){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=peaks)return;
    const double* q=packed+5LL*p;
    double center=q[0],base=q[2],size=q[3],strain=q[4];
    double theta=center*(PI/360.);
    double t=tan(theta);
    double hg2=u*t*t+v*t+base*base;
    if(!(center>0.&&center<180.&&hg2>0.&&size>0.&&strain>=0.&&base>0.)){
        atomicExch(invalid,1);lengths[p]=0;return;
    }
    double hg=sqrt(hg2);
    double hl=(use_size?scherrer*wave/(size*10.*cos(theta))*(180./PI):0.)
              +(use_strain?4.*strain*t*(180./PI):0.);
    double h=hg,e=0.;
    if(hl>1.e-15){
        double hg2=hg*hg,hg3=hg2*hg,hg4=hg3*hg,hg5=hg4*hg;
        double hl2=hl*hl,hl3=hl2*hl,hl4=hl3*hl,hl5=hl4*hl;
        h=pow(hg5+2.69269*hg4*hl+2.42843*hg3*hl2+
              4.47163*hg2*hl3+0.07842*hg*hl4+hl5,0.2);
        double r=hl/h;
        e=fmin(1.,fmax(0.,1.36603*r-0.47719*r*r+0.11116*r*r*r));
    }
    double rad=truncate*h;
    double f=floor((center-rad-axis0)/step);
    double l=ceil((center+rad-axis0)/step);
    if(!isfinite(h)||!isfinite(e)||!(h>0.)||f<-2147480000.||l>2147480000.||
       l-f>16000000.||l<f){
        atomicExch(invalid,1);lengths[p]=0;return;
    }
    first[p]=(int)f;last[p]=(int)l;fwhm[p]=h;eta[p]=e;
    lengths[p]=(long long)last[p]-first[p]+1;
    atomicMax(maxrad+row[p],(int)ceil(rad/step)+3);
}

extern "C" __global__ void normalize_peaks(
    const double* packed,const int* first,const int* last,
    const double* fwhm,const double* eta,const long long* offsets,
    const double axis0,const double step,K* values,int* invalid,
    const int peaks,const long long capacity){
    __shared__ int skip;
    if(threadIdx.x==0) skip=(*invalid || offsets[peaks]>capacity);
    __syncthreads();
    if(skip) return;
    int p=blockIdx.x;
    int tid=threadIdx.x;
    __shared__ double s[128];
    long long start=offsets[p];
    long long n=offsets[p+1]-start;
    double center=packed[5LL*p];
    double h=fwhm[p],e=eta[p];
    double sum=0.;
    K hh=(K)h,ee=(K)e;
    for(long long j=tid;j<n;j+=blockDim.x){
        double theta=axis0+(double)(first[p]+j)*step-center;
        K z=(K)(theta/h);
        K z2=z*z;
        K g=(K)0;
        if (!(z2>(K)36 && ee>=(K)1.e-8 && hh>(K)1.e-100 && hh<(K)1.e100))
            g=(K)(sqrt(4.*LN2/PI))/hh*kexp((K)(-4.*LN2)*z2);
        K l=(K)2/((K)PI*hh*((K)1+(K)4*z2));
        K y=((K)1-ee)*g+ee*l;
        values[start+j]=y;
        sum+=(double)y;
    }
    s[tid]=sum;
    __syncthreads();
    for(int stride=64;stride;stride>>=1){
        if(tid<stride)s[tid]+=s[tid+stride];
        __syncthreads();
    }
    double integral=s[0]*step;
    if(!(integral>0.)||!isfinite(integral)){
        if(tid==0)atomicExch(invalid,1);
        return;
    }
    double scale=packed[5LL*p+1]/integral;
    for(long long j=tid;j<n;j+=blockDim.x)
        values[start+j]=(K)((double)values[start+j]*scale);
}

extern "C" __global__ void gather_spectrum(
    const double* packed,const int* first,const int* last,
    const long long* offsets,const int* row_offsets,const int* maxrad,
    const K* values,const double axis0,const double step,
    const int grid_n,float* output,const int peaks,const long long capacity,const int* invalid){
    if (*invalid || offsets[peaks]>capacity) return;
    int view=blockIdx.y;
    int bin=blockIdx.x*blockDim.x+threadIdx.x;
    if(bin>=grid_n)return;
    int begin=row_offsets[view],end=row_offsets[view+1];
    int rad=maxrad[view];
    double lo=axis0+((double)bin-rad)*step;
    double hi=axis0+((double)bin+rad)*step;
    // Sorted center values allow a conservative range search.
    int a=begin,b=end;
    while(a<b){int m=a+(b-a)/2;if(packed[5LL*m]<lo)a=m+1;else b=m;}
    double sum=0.;
    for(int p=a;p<end;p++){
        if(packed[5LL*p]>hi)break;
        if(bin>=first[p]&&bin<=last[p])
            sum+=(double)values[offsets[p]+bin-first[p]];
    }
    output[(long long)view*grid_n+bin]=(float)sum;
}

// Immutable canonical Train peak positions are resident on device.
// IEEE FP64 addition applies the dynamically sampled shift on every view.
extern "C" __global__ void pack_resident(
    const double* ideal,const long long* indices,const double* areas,
    const int* rows,const double* attrs,const int count,double* packed){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=count)return;
    const double* a=attrs+4LL*rows[p];
    double* q=packed+5LL*p;
    q[0]=ideal[indices[p]]+a[0];
    q[1]=areas[p];
    q[2]=a[1];q[3]=a[2];q[4]=a[3];
}
