import numpy as n
def features(x):
 x=x.astype(float)
 m=x[[12,13,14,15,25,24,27,26]].reshape(2,4,-1)
 b=m[:,[0,1,0,2]]-m[:,[2,3,1,3]]
 fb=n.fft.rfft(b.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 db=abs(fb)**2+1e-30
 vb=n.stack([n.log(db[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hb=vb[0]-vb[1]
 g=m.mean(1,keepdims=True)
 fg=n.fft.rfft(g.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dg=abs(fg)**2+1e-30
 vg=n.stack([n.log(dg[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hg=vg[0]-vg[1]
 fm=n.fft.rfft(m.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dm=abs(fm)**2+1e-30
 vm=n.stack([n.log(dm[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hm=vm[0]-vm[1]
 return n.concatenate([(n.quantile(hb[:,2:12],[.2,.5,.8],axis=1)).ravel(),(n.diff(hg[:,2:12].mean(1),axis=-1)).ravel(),(hm[:,2:12].reshape(hm.shape[0],5,2,4).mean(2)).ravel()])
def score(x,w):return features(x)@w[:-1]+w[-1]
