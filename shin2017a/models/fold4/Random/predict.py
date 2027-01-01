import numpy as n
def features(x):
 x=x.astype(float)
 a=x[[0,1,2,3,8,12,13,14,15,16,17,18,19,20,7,5,6,4,9,25,24,27,26,29,28,23,22,21]].reshape(2,14,-1)
 fa=n.fft.rfft(a.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 da=abs(fa)**2+1e-30
 va=n.stack([n.log(da[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 ha=va[0]-va[1]
 m=x[[12,13,14,15,25,24,27,26]].reshape(2,4,-1)
 fm=n.fft.rfft(m.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dm=abs(fm)**2+1e-30
 vm=n.stack([n.log(dm[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hm=vm[0]-vm[1]
 r=m-a[:,[2,11,9,10]].mean(1,keepdims=True)
 fr=n.fft.rfft(r.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dr=abs(fr)**2+1e-30
 vr=n.stack([n.log(dr[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hr=vr[0]-vr[1]
 return n.concatenate([(ha[:,2:12].mean(1)).ravel(),(hm[:,2:12].reshape(hm.shape[0],5,2,4).mean(2)).ravel(),(hr[:,12:].mean(1)-hr[:,4:12].mean(1)).ravel()])
def score(x,w):return features(x)@w[:-1]+w[-1]
