import glob,sys
def rd(p,k):
    f=glob.glob(p+'*16000_%s.asc'%k)[0]; return [float(x) for l in open(f).read().split('\n')[6:] for x in l.split()]
def cmp(n,a,b):
    T1,T2=rd(a,'Temperature'),rd(b,'Temperature'); S1,S2=rd(a,'SolidifiedLavaThickness'),rd(b,'SolidifiedLavaThickness')
    d=[abs(x-y) for x,y in zip(S1,S2)]
    a1={i for i,x in enumerate(S1) if x>0}; a2={i for i,x in enumerate(S2) if x>0}
    print('%-42s T diff %4d | solid diff>1m %5d max %.2f m | cells %d/%d IoU %.3f | tot %.2f %.2f'%(n,sum(x!=y for x,y in zip(T1,T2)),sum(x>1 for x in d),max(d),len(a1),len(a2),len(a1&a2)/len(a1|a2),sum(S1),sum(S2)))
if len(sys.argv)!=3: sys.exit("usage: compare_maps.py prefix1 prefix2   (e.g. data/2006/output_global_2006_0000000 ...)")
cmp('comparison',sys.argv[1],sys.argv[2])
