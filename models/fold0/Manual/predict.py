import numpy as n
def features(x):
 x=x.astype(float)
 m=x[[12,13,14,15,25,24,27,26]].reshape(2,4,-1)
 fm=n.fft.rfft(m.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dm=abs(fm)**2+1e-30
 vm=n.stack([n.log(dm[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hm=vm[0]-vm[1]
 l=m-m.mean(1,keepdims=True)
 fl=n.fft.rfft(l.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dl=abs(fl)**2+1e-30
 vl=n.stack([n.log(dl[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hl=vl[0]-vl[1]
 a=x[[0,1,2,3,8,12,13,14,15,16,17,18,19,20,7,5,6,4,9,25,24,27,26,29,28,23,22,21]].reshape(2,14,-1)
 r=m-a[:,[2,11,9,10]].mean(1,keepdims=True)
 fr=n.fft.rfft(r.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dr=abs(fr)**2+1e-30
 vr=n.stack([n.log(dr[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hr=vr[0]-vr[1]
 b=m[:,[0,1,0,2]]-m[:,[2,3,1,3]]
 fb=n.fft.rfft(b.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 ub=n.stack([n.log(1e-30+(abs(fb[...,i-1:j])**2).mean(-1)) for i,j in [(6,9),(10,14),(15,18),(20,26),(28,35)]],-1)
 jb=ub[0]-ub[1]
 qb=jb[...,1::2]-(jb[...,::2][...,:-1]+jb[...,2::2])*.5
 return n.concatenate([(n.quantile(hm[:,2:12],[.2,.5,.8],axis=1)).ravel(),(n.quantile(hl[:,2:12],[.2,.5,.8],axis=1)).ravel(),(n.quantile(hr[:,2:12],[.2,.5,.8],axis=1)).ravel(),(n.quantile(n.tanh(qb[:,2:12]),[.2,.5,.8],axis=1)).ravel(),(n.tanh(jb[:,2:12].mean(1)-jb[:,12:].mean(1))).ravel()])
def score(x,w):return features(x)@w[:-1]+w[-1]
