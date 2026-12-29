# Counts, for every kernel, the double-precision operations and the distinct
# 32-byte sectors of global memory it touches (= DRAM traffic with ideal reuse in
# the L2 cache), averaged over one step every SAMPLE. It creates count_ops.cpp
# from the serial program. Run it in a COPY of the project folder:
#   python3 count_ops_patch.py && mv sciara_fv2.cpp sciara_fv2.txt
#   g++ -O2 -w *.cpp -o cnt -DSAMPLE=100 -DOPS_POW=119.0 -DOPS_SQRT=13.0 -DOPS_DIV=15.0 -DOPS_CBRT=16.0
#   ./cnt data/2006/2006_000000000000.cfg out 1000 1000 1.0
# The OPS_* costs are the double-precision instructions of pow, sqrt, / and cbrt
# in the assembly of nvcc 13.3 for sm_75 (cuobjdump -sass), fused multiply-add = 2.
# Tiled and fused versions: 32x16 blocks; Register Tiling: 128 threads x 16 rows.
# builds count_ops.cpp from the serial source: same simulation + per-kernel counters
s=open('sciara_fv2.cpp').read()
hook=r'''
#include <vector>
#include <algorithm>
// ---- counters (averages per step, sampled) --------------------------------
static const double POW=OPS_POW,SQ=OPS_SQRT,DV=OPS_DIV,CB=OPS_CBRT;
struct Sec{ std::vector<uint32_t> t; uint32_t e=0; long n=0; void init(size_t s){t.assign(s,0);} void clr(){e++;n=0;} void hit(size_t dbl){size_t k=dbl/4; if(t[k]!=e){t[k]=e;n++;}} };
static double A[16][3]; static long NS=0; // flops, dram bytes, shared bytes
static long lavaTot=0;
enum{GO,GM,TO,TM,RO,RM,CE,CO,TD,BC,RE};
static Sec q[12];
static double cellO(Sciara*s,int i,int j,int&nz){ // flops of outflows of a lava cell, nz = nonzero flows
  int c=s->domain->cols; double h0=GET(s->substates->Sh,c,i,j); nz=0; if(h0<=0) return 0;
  int R=s->domain->rows; double sz0=GET(s->substates->Sz,c,i,j),T=GET(s->substates->ST,c,i,j);
  double f=4+2*POW+1+1; double rr=pow(10.0,s->parameters->a+s->parameters->b*T),hc=pow(10.0,s->parameters->c+s->parameters->d*T),w=s->parameters->Pc;
  double H[9];int el[9];H[0]=sz0;el[0]=0;double cl=sz0+h0;double zz[9];
  for(int k=1;k<9;k++){int ni=i+s->X->Xi[k],nj=j+s->X->Xj[k]; if(ni<0||nj<0||ni>=R||nj>=c){el[k]=2;continue;}
    double sz=GET(s->substates->Sz,c,ni,nj),hk=GET(s->substates->Sh,c,ni,nj); zz[k]=(k<5?sz:sz0-(sz0-sz)*0.7071067811865475)+hk; f+=k<5?1:4; H[k]=zz[k]; el[k]=!(cl>zz[k]);}
  double avg;int cnt,lp; do{lp=0;avg=h0;cnt=0;for(int k=0;k<9;k++)if(!el[k]){avg+=H[k];cnt++;f+=1;} if(cnt){avg/=cnt;f+=DV;} for(int k=0;k<9;k++)if(!el[k]&&avg<=H[k]){el[k]=1;lp=1;}}while(lp);
  for(int k=1;k<9;k++){ if(el[k]==2)continue; f+=k<5?1:4; double d=cl-zz[k]; double ct=w/sqrt(w*w+d*d); f+=1+2+SQ+DV+1; if(!el[k]&&h0>hc*ct){f+=2; if(rr*(avg-H[k])!=0)nz++;}}
  return f; }
static void nb(Sciara*s,Sec&S,int i,int j,size_t base){int c=s->domain->cols,R=s->domain->rows;for(int k=1;k<9;k++){int ni=i+s->X->Xi[k],nj=j+s->X->Xj[k];if(ni>=0&&nj>=0&&ni<R&&nj<c)S.hit(base+(size_t)ni*c+nj);}}
static int inv[8]={3,2,1,0,6,7,4,5};
static void before(Sciara*s){ // state before the flow kernels
  int R=s->domain->rows,c=s->domain->cols; size_t n=((size_t)R*c+3)/4*4; double*Sh=s->substates->Sh;
  // bases of the arrays: Sh 0, Sz 1, ST 2, Sh_next 3, ST_next 4, Sf 5..12
  for(int k=0;k<8;k++){ if(q[k].t.empty())q[k].init(14*n); q[k].clr(); }
  double fo=0; long lava=0; std::vector<double> F((size_t)R*c); std::vector<unsigned char> NZ((size_t)R*c);
  for(int i=0;i<R;i++)for(int j=0;j<c;j++){size_t p=(size_t)i*c+j;int nz;F[p]=cellO(s,i,j,nz);NZ[p]=nz;fo+=F[p];
    q[0].hit(p); q[1].hit(p);q[1].hit(n+p); // Global reads Sh of all cells; the tiled ones Sh and Sz of all
    q[2].hit(p); q[2].hit(2*n+p); nb(s,q[2],i,j,2*n); // fused: Sh, ST (own+neigh) of all cells
    q[4].hit(p); q[4].hit(2*n+p); // CfAMo: Sh, ST of its own cell
    if(Sh[p]>0){lava++; for(int k=0;k<5;k++){if(k==3)continue; q[k].hit(p);q[k].hit(n+p);q[k].hit(2*n+p);nb(s,q[k],i,j,0);nb(s,q[k],i,j,n);}
      for(int m=0;m<8;m++){q[0].hit((5+m)*n+(p));q[1].hit((5+m)*n+p);} } }
  lavaTot+=lava;
  double B0=32.0*q[0].n,B1=32.0*q[1].n;
  A[GO][0]+=fo;A[GO][1]+=B0; A[TO][0]+=fo;A[TO][1]+=B1; A[RO][0]+=fo;A[RO][1]+=B1;
  double cells=(double)R*c;
  // shared bytes
  auto tiles=[&](int bx,int by,int ox,int oy,double&fl,double&th,double&lv,double&nz,double&inr){fl=th=lv=nz=inr=0;for(int gy=0;gy*oy<R;gy++)for(int gx=0;gx*ox<c;gx++)for(int ty=0;ty<by;ty++)for(int tx=0;tx<bx;tx++){int i=gy*oy+ty-(by>oy),j=gx*ox+tx-(bx>ox);if(i<0||j<0||i>=R||j>=c)continue;size_t p=(size_t)i*c+j;th++;fl+=F[p];if(Sh[p]>0)lv++;nz+=NZ[p];}};
  double fl,th,lv,nz,inr; tiles(32,16,30,14,fl,th,lv,nz,inr);
  A[TO][2]+=8*(2*th+cells+lava*(1+32)); A[TM][2]+=8*(th+cells*9);
  double nxt=0; // cells written by the mass balance are counted in after()
  (void)nxt;
  A[CE][0]+=fl; A[CO][0]+=fl;
  A[CE][2]+=8*(8*th+16*cells); A[CO][2]+=8*(2*th+4*nz+2*cells);
  A[CO][0]+=th+ 8*2*th + th*8 + 2*nz + 3*cells; // h*T; sums of f and f*T; scatter; final
  double t2,f2,l2,z2; tiles(128,16,126,16,f2,t2,l2,z2,inr); A[RO][2]+=8*(2*t2+ 12*cells); A[RM][2]+=8*(t2+6*cells);
}
static void after(Sciara*s,const std::vector<double>&dummy){}
static void mass(Sciara*s){ // Sf ready, before the swap
  int R=s->domain->rows,c=s->domain->cols; size_t n=((size_t)R*c+3)/4*4; double f=0; q[3].clr(); q[5].clr(); long wr=0;
  for(int i=0;i<R;i++)for(int j=0;j<c;j++){size_t p=(size_t)i*c+j;f+=1; q[3].hit(p);q[3].hit(2*n+p);nb(s,q[3],i,j,2*n); double h=s->substates->Sh[p];
    for(int m=1;m<9;m++){int ni=i+s->X->Xi[m],nj=j+s->X->Xj[m]; if(ni<0||nj<0||ni>=R||nj>=c)continue; f+=6; size_t a=(5+inv[m-1])*n+(size_t)ni*c+nj,b=(5+m-1)*n+p; q[3].hit(a);q[3].hit(b);
      h+=s->substates->Sf[(size_t)inv[m-1]*R*c+(size_t)ni*c+nj]-s->substates->Sf[(size_t)(m-1)*R*c+p];}
    if(h>0){f+=DV;wr++;q[3].hit(3*n+p);q[3].hit(4*n+p);q[5].hit(3*n+p);q[5].hit(4*n+p);} }
  double B=32.0*q[3].n,W=32.0*q[5].n; A[GM][0]+=f;A[GM][1]+=B;A[TM][0]+=f;A[TM][1]+=B;A[RM][0]+=f;A[RM][1]+=B;
  A[CE][0]+=f; A[CO][0]+=wr*DV; A[CE][1]+=32.0*q[2].n+W; A[CO][1]+=32.0*q[4].n+W; }
static void drop(Sciara*s){int R=s->domain->rows,c=s->domain->cols;size_t n=((size_t)R*c+3)/4*4;double f=0;q[6].clr();
  for(size_t p=0;p<(size_t)R*c;p++){q[6].hit(p);q[6].hit(n+p);q[6].hit(2*n+p);if(s->substates->Sh[p]>0){q[6].hit(12*n+p/8);f+=2+5+4+1+DV+DV+CB; q[7].hit(p);}}
  long w=0;static Sec o; if(o.t.empty())o.init(n);o.clr();for(size_t p=0;p<(size_t)R*c;p++)if(s->substates->Sh[p]>0)o.hit(p);
  A[TD][0]+=f;A[TD][1]+=32.0*(q[6].n+o.n); A[BC][0]+=0;A[BC][1]+=(double)R*c+2*8*2*(R+c); A[RE][0]+=(double)R*c;A[RE][1]+=8.0*R*c; A[RE][2]+=8*128*(256+3*255.0); NS++;}
'''
k=s.index('// ----------------------------------------------------------------------------\n// Function main()')
s=s[:k]+hook+s[k:]
a='    // Apply the outflows kernel to the whole domain\n'; assert s.count(a)==1
s=s.replace(a,'    const bool smp=(sciara->simulation->step%SAMPLE==0); if(smp) before(sciara);\n'+a)
a='''        massBalance(i, j, sciara);
    swap('''; assert s.count(a)==1
s=s.replace(a,'''        massBalance(i, j, sciara);
    if(smp) mass(sciara);
    swap(''')
a='    // Apply the temperatureDrop kernel to the whole domain\n'; assert s.count(a)==1
s=s.replace(a,'    if(smp) drop(sciara);\n'+a)
a='  printf("Step %d\\n"'; assert s.count(a)==1
s=s.replace(a,'''  { const char*nm[]={"global,outflows","global,massBalance","tiled,outflows","tiled,massBalance","regtiled,outflows","regtiled,massBalance","cfame,fused","cfamo,fused","all,temperatureDrop","all,boundaryConditions","all,reduceSum"};
    printf("#samples %ld lava_cells %.1f\\nversion,kernel,flops,dram_bytes,shared_bytes,ai_dram,ai_shared\\n",NS,(double)lavaTot/NS);
    for(int k=0;k<11;k++)printf("%s,%.0f,%.0f,%.0f,%.4f,%s\\n",nm[k],A[k][0]/NS,A[k][1]/NS,A[k][2]/NS,A[k][0]/A[k][1],A[k][2]?std::to_string(A[k][0]/A[k][2]).c_str():""); fflush(stdout);}
'''+a)
s=s.replace('#include <stdint.h>','#include <stdint.h>\n#include <string>',1)
open('count_ops.cpp','w').write(s)
