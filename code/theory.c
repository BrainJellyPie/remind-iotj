// theory.c : exhaustive search for the best periodic review schedule of a small network (model-based, deterministic belief).  gcc -O3 -march=native -ffast-math -shared -fPIC
#include <math.h>
#include <string.h>
typedef double R;
static inline R tail4(R z2){ R u2=z2/(4.0+z2),u=sqrt(u2); return 1.0-u*(1.5-0.5*u2); }
static R sim(int N,const R*rho,const R*Q,const R*eps,const int*seq,int L,R*C,int rep){ // average cost over the last period, starting from C (in place)
  R cost=0;
  for(int r=0;r<rep;r++){ cost=0; for(int t=0;t<L;t++){
      for(int i=0;i<N;i++) for(int j=0;j<N;j++) C[i*N+j]=rho[i]*rho[j]*C[i*N+j]+Q[i*N+j];
      int s=seq[t]; R S=1.0/(C[s*N+s]+1e-6),k[8]; for(int i=0;i<N;i++) k[i]=C[s*N+i];
      for(int i=0;i<N;i++) for(int j=0;j<N;j++) C[i*N+j]-=k[i]*k[j]*S;
      for(int i=0;i<N;i++) if(i!=s) cost+=tail4(eps[i]*eps[i]/(C[i*N+i]+1e-12)); } }
  return cost/L;
}
// best average cost over all periodic schedules with period 1..Lmax; best[] receives the schedule, returns its length in *Lb
R exhaust(int N,const R*rho,const R*Q,const R*eps,int Lmax,int*best,int*Lb){
  R bc=1e30; int seq[16]; R C[64],C0[64]; for(int i=0;i<N;i++) for(int j=0;j<N;j++) C0[i*N+j]=Q[i*N+j]/(1-rho[i]*rho[j]);
  for(int L=1;L<=Lmax;L++) for(int s=0;s<N;s++){ // s is the smallest index in the schedule and is rotated to the front
      for(int t=0;t<L;t++) seq[t]=s;
      while(1){ memcpy(C,C0,sizeof(R)*N*N); int rep=1+(24+L-1)/L; R c=sim(N,rho,Q,eps,seq,L,C,rep);
        if(c<bc-1e-9){ R c2=sim(N,rho,Q,eps,seq,L,C,1+120/L); if(c2<bc-1e-9){bc=c2;*Lb=L;memcpy(best,seq,sizeof(int)*L);} }
        int p=L-1; while(p>=1&&seq[p]==N-1){seq[p]=s;p--;} if(p<1) break; seq[p]++; } }
  return bc;
}
