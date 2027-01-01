import numpy as n
def features(x):
 x=x.astype(float)
 m=x[[12,13,14,15,25,24,27,26]].reshape(2,4,-1)
 l=m-m.mean(1,keepdims=True)
 fl=n.fft.rfft(l.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dl=abs(fl)**2+1e-30
 vl=n.stack([n.log(dl[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hl=vl[0]-vl[1]
 fm=n.fft.rfft(m.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dm=abs(fm)**2+1e-30
 vm=n.stack([n.log(dm[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hm=vm[0]-vm[1]
 return n.concatenate([(hl[:,12:].mean(1)-hl[:,4:12].mean(1)).ravel(),(n.diff(hm[:,2:12].mean(1),axis=-1)).ravel()])
def score(x,w):return features(x)@w[:-1]+w[-1]
