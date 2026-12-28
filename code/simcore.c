// simcore.c : hot loops of the polling simulator.  gcc -O3 -march=native -ffast-math -shared -fPIC -o simcore.so simcore.c -lm
// All matrices are row-major double arrays owned by numpy.
#include <math.h>
#include <string.h>
#include <stdlib.h>
typedef double R;

// ---- digital twin (Kalman filter shared by every policy) ------------------------------------------------------
void predict(int N,const R*rho,const R*Q,const R*vol,const R*x,const R*C,R*xp,R*Cp){
  for(int i=0;i<N;i++){ xp[i]=rho[i]*x[i]; const R ri=rho[i],vi=vol[i]; const R*c=C+(long)i*N,*q=Q+(long)i*N; R*o=Cp+(long)i*N;
    for(int j=0;j<N;j++) o[j]=ri*rho[j]*c[j]+vi*vol[j]*q[j]; }
}
// sequential scalar updates with m readings; x and C are updated in place (exactly the batch update for diagonal noise om)
void update(int N,R*x,R*C,int m,const int*sel,const R*y,R om){
  R*k=(R*)malloc(sizeof(R)*N);
  for(int b=0;b<m;b++){ int s=sel[b]; const R*c=C+(long)s*N; R S=1.0/(c[s]+om), r=y[b]-x[s];
    for(int i=0;i<N;i++) k[i]=c[i];
    for(int i=0;i<N;i++) x[i]+=k[i]*S*r;
    for(int i=0;i<N;i++){ R a=k[i]*S; R*o=C+(long)i*N; for(int j=0;j<N;j++) o[j]-=a*k[j]; } }
  for(int i=0;i<N;i++) if(C[(long)i*N+i]<1e-9) C[(long)i*N+i]=1e-9;
  free(k);
}

// ---- forgetting curves ----------------------------------------------------------------------------------------
static inline R tail4(R z2){ // P(|t_4|>z), argument z^2
  R u2=z2/(4.0+z2),u=sqrt(u2); return 1.0-u*(1.5-0.5*u2); }
static inline R tailg(R z){ return erfc(z*0.70710678118654752); }

// Value table of the average-cost review problem for every sensor.
//   prior variance v, scale multipliers m (current uncertainty) and kap (future volatility), AR coefficient rho, innovation variance q,
//   volf[N*H] volatility of the next H steps, tolerance eps, review price lam.
//   Hout[N*L]: relative cost of not reviewing now when a fraction phi=(l/(L-1))^2 of the prior variance remains.  Hout[.,0] = -lam.
//   rent[N], tau[N]: average cost and length of the best review cycle;  F0[N]: current forgetting probability.
void value_tables(int N,int L,int H,const R*v,const R*m,const R*kap,const R*rho,const R*q,const R*volf,const R*eps,R lam,R*Hout,R*rent,R*tau,R*F0){
  R S[512],G[512],P2[512];
  for(int i=0;i<N;i++){
    R r2=rho[i]*rho[i],k2=kap[i]*kap[i]*q[i],e2=eps[i]*eps[i]; S[0]=0;P2[0]=1; const R*vf=volf+(long)i*H;
    for(int k=1;k<H;k++){ S[k]=r2*S[k-1]+k2*vf[k]*vf[k]; P2[k]=P2[k-1]*r2; }
    for(int k=0;k<H;k++) G[k]=tail4(e2/(S[k]+1e-12));
    G[0]=0; R c=lam,g=1e30; int bt=1; for(int t=1;t<=H;t++){ c+=G[t-1]; if(c/t<g){g=c/t;bt=t;} }
    rent[i]=g;tau[i]=bt; R mv=m[i]*m[i]*v[i];
    Hout[(long)i*L]=-lam;
    for(int l=1;l<L;l++){ R f=(R)l/(L-1),a=mv*f*f,T[512]; for(int k=0;k<H;k++) T[k]=tail4(e2/(a*P2[k]+S[k]+1e-12));
      R s=0,b=1e30; for(int k=0;k<H;k++){ s+=T[k]-g; if(s<b) b=s; }
      Hout[(long)i*L+l]=b; if(l==L-1) F0[i]=T[0]; }
  }
}
// Same quantity for a finite look-ahead with discount (used by ablations): sum_k gam^k F(phi,k), k<h
void lookahead_tables(int N,int L,int h,R gam,const R*v,const R*m,const R*kap,const R*rho,const R*q,const R*volf,int H,const R*eps,int gauss,R*Hout){
  for(int i=0;i<N;i++){ R r2=rho[i]*rho[i],k2=kap[i]*kap[i]*q[i],e=eps[i],mv=m[i]*m[i]*v[i]; const R*vf=volf+(long)i*H;
    for(int l=0;l<L;l++){ R f=(R)l/(L-1),a=mv*f*f,S=0,g=1,s=0; for(int k=0;k<h;k++){ if(k){S=r2*S+k2*vf[k]*vf[k];a*=r2;g*=gam;} R z2=e*e/(a+S+1e-12); s+=g*(gauss?tailg(sqrt(z2)):tail4(z2)); } Hout[(long)i*L+l]=s; } }
}

// ---- batch selection by potential drop --------------------------------------------------------------------------
// tot(i)=sum_j H_j(s_j)-H_j(s_j(1-c r_ij^2));  after each pick the joint covariance is conditioned on it.
// own: weight of the picked sensor's own drop is 1.  assoc=0 keeps only the own drop.  gains[b] returns the drop of pick b.
void greedy(int N,const R*Cp,const R*H,int L,int B,R assoc,R om,const unsigned char*ban,int*sel,R*gains){
  R*C=(R*)aligned_alloc(64,sizeof(R)*(((long)N*N+7)/8*8)); int M=(N+7)/8*8; R*bf=(R*)aligned_alloc(64,sizeof(R)*M*6),*v0=bf,*c=bf+M,*hv=bf+2*M,*vi=bf+3*M,*rt=bf+4*M,*nu=bf+5*M; char*used=(char*)calloc(N,1);
  memcpy(C,Cp,sizeof(R)*N*N); for(int i=0;i<N;i++){ v0[i]=C[(long)i*N+i]>1e-12?C[(long)i*N+i]:1e-12; nu[i]=1; }
  const R w=L-1; const int L2=L-2;
  for(int b=0;b<B;b++){
    for(int j=0;j<N;j++){ R vj=C[(long)j*N+j]; if(vj<1e-12)vj=1e-12; vi[j]=1.0/vj; R p=vj/v0[j]; if(p>1)p=1; rt[j]=p; R u=sqrt(p)*w; int k=(int)u; if(k>L2)k=L2; R f=u-k; const R*h=H+(long)j*L; hv[j]=used[j]?h[0]:h[k]+f*(h[k+1]-h[k]); }
    R best=-1e30;int bi=-1;
    for(int i=0;i<N;i++){ if(used[i]||(ban&&ban[i])) continue;
      R tot=hv[i]-H[(long)i*L];
      if(assoc>0){ const R*restrict ci=C+(long)i*N; const R a=assoc*vi[i]; R s=0;
        #pragma GCC ivdep
        for(int j=0;j<N;j++){ R r2=ci[j]*ci[j]*a*vi[j]; r2=r2<4e-3?0:r2; r2=r2>1?1:r2; R u=sqrt((1-r2)*rt[j])*w; int k=(int)u; k=k>L2?L2:k; R f=u-k; R h0=H[j*L+k],h1=H[j*L+k+1]; s+=nu[j]*(hv[j]-(h0+f*(h1-h0))); }
        { R r2=assoc; r2=r2>1?1:r2; R u=sqrt((1-r2)*rt[i])*w; int k=(int)u; k=k>L2?L2:k; R f=u-k; const R*h=H+(long)i*L; s-=hv[i]-(h[k]+f*(h[k+1]-h[k])); }   // the own drop is already in tot
        tot+=s; }
      if(tot>best){best=tot;bi=i;} }
    if(bi<0) break; sel[b]=bi;gains[b]=best;used[bi]=1;nu[bi]=0;
    R S=1.0/(C[(long)bi*N+bi]+om); for(int j=0;j<N;j++) c[j]=C[(long)bi*N+j];
    for(int i=0;i<N;i++){ R a=c[i]*S; R*o=C+(long)i*N; for(int j=0;j<N;j++) o[j]-=a*c[j]; }
  }
  free(C);free(bf);free(used);
}
// D-optimal: repeatedly take the largest conditional variance
void dopt(int N,const R*Cp,int B,R om,const unsigned char*ban,int*sel){
  R*C=(R*)malloc(sizeof(R)*N*N),*c=(R*)malloc(sizeof(R)*N); memcpy(C,Cp,sizeof(R)*N*N); char*u=(char*)malloc(N); memcpy(u,ban,N);
  for(int b=0;b<B;b++){ int bi=0;R m=-1; for(int i=0;i<N;i++) if(!u[i]&&C[(long)i*N+i]>m){m=C[(long)i*N+i];bi=i;} sel[b]=bi;u[bi]=1; R S=1.0/(C[(long)bi*N+bi]+om);
    for(int j=0;j<N;j++) c[j]=C[(long)bi*N+j]; for(int i=0;i<N;i++){R a=c[i]*S;R*o=C+(long)i*N;for(int j=0;j<N;j++)o[j]-=a*c[j];} }
  free(C);free(c);free(u);
}
