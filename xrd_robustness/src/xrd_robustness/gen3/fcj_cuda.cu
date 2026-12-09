/*
Copyright 2010, UChicago Argonne, LLC, Operator of Argonne National Laboratory. All rights reserved.
Gen3 forward-only port by OpenAI Dot for AI4science. See LICENSE_GSASII.txt.
This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.
*/
/*
 * CW FCJ forward-only CUDA port. Native formulas validated against
 * GSAS-II v5.5.2 feb99aa, powsubs/psvfcjo, psvoigt, lorentz and pypowder.for.
 * Compute traces, not fitting derivatives. Source attribution in adjacent receipt.
 */
#define RPD 0.017453292519943f
#define S2F 2.35482005f
#define MAXQ 200
__constant__ int ORD[34]={2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,40,50,60,70,80,90,100,110,120,140,160,180,200,220,240,260,280,300,400};

extern "C" __global__ void prepare_fcj(const float* r,int n,float shl,const float* qw,
        float* meta,int* nq,float* shifts,float* weights) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float c=r[4*i],s=r[4*i+1],gam=r[4*i+2],amp=r[4*i+3];
    float f=S2F*fmaxf(sqrtf(s),.001f);
    float f2=f*f,g2=gam*gam;
    float h=expf(.2f*logf(f2*f2*f+2.69269f*f2*f2*gam+2.42843f*f2*f*g2+4.47163f*f2*g2*gam+.07842f*f*g2*g2+g2*g2*gam));
    float rat=gam/h;
    float eta=rat*(1.36603f+rat*(-.47719f+.11116f*rat));
    float tth=100.f*c;
    float theta=.01f*tth;
    float cs=cosf(RPD*theta),ss=sinf(RPD*theta);
    float bound=fmaxf((2.355f*sqrtf(s)+gam)*.01f,.0001f);
    float low=50.f*(bound+shl*fabsf(cosf(c*RPD)));
    float high=75.f*bound;
    if(c>90.f) {float tmp=low;low=high;high=tmp;}
    meta[8*i]=c;meta[8*i+1]=c-low;meta[8*i+2]=c+high;
    meta[8*i+3]=2.f*h/3.1415292654f*eta;
    meta[8*i+4]=S2F/(2.506628275f*h)*(1.f-eta);
    meta[8*i+5]=h*h;
    meta[8*i+6]=-.5f/((h/S2F)*(h/S2F));
    meta[8*i+7]=amp;
    if(shl==0.f){nq[i]=1;shifts[MAXQ*i]=tth;weights[MAXQ*i]=1.f;return;}
    float emin=acosf(fmaxf(-1.f,fminf(1.f,sqrtf(1.f+shl*shl)*cs)))/RPD;
    float einfl=acosf(fmaxf(-1.f,fminf(1.f,cs)))/RPD;
    int target=(int)(fabsf(theta-emin)*(gam>0.f?300.f/gam:200.f));
    int k=0;while(k<33 && ORD[k]<target) ++k;
    int count=ORD[k]/2;
    float sum=0.f;
    for(int q=0;q<count;++q){
      float delta=emin+(theta-emin)*qw[2*(MAXQ*k+q)];
      float u=cosf(delta*RPD),v=sinf(delta*RPD);
      float geom=tth>4500.f?u*u-cs*cs:ss*ss-v*v;
      float p=geom>0.f?fabsf(cs)/sqrtf(geom):1.f;
      float dis=fabsf(delta-emin)>fabsf(einfl-emin)?shl*p:-1.f+shl*p;
      float w=(dis/u)*qw[2*(MAXQ*k+q)+1];
      shifts[MAXQ*i+q]=100.f*delta;
      weights[MAXQ*i+q]=w;sum+=w;
    }
    nq[i]=count;
    for(int q=0;q<count;++q) weights[MAXQ*i+q]/=sum;
}

extern "C" __global__ void render_fcj(const float* x,int nx,const float* meta,const int* nq,
        const float* shifts,const float* weights,int nr,float* y) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=nx)return;
    float a=x[j],value=0.f;
    const float xx0=100.f*a;
    for(int i=0;i<nr;++i) {
      const float *m=meta+8*i;
      if(a<m[1] || a>=m[2])continue;
      const float center100=100.f*m[0];
      const float z0=(a-m[0])*100.f+center100;
      float term=0.f;
      for(int q=0;q<nq[i];++q) {
        float z=z0-shifts[MAXQ*i+q], z2=z*z;
        float f=m[3]/(m[5]+4.f*z2)+m[4]*expf(fmaxf(-20.f,m[6]*z2));
        term+=weights[MAXQ*i+q]*f;
      }
      value+=m[7]*term;
    }
    y[j]=value;
}
