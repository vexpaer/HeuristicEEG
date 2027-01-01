import numpy as n
def features(x):
 x=x.astype(float)
 a=x[[0,1,2,3,8,12,13,14,15,16,17,18,19,20,7,5,6,4,9,25,24,27,26,29,28,23,22,21]].reshape(2,14,-1)
 fa=n.fft.rfft(a.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 da=abs(fa)**2+1e-30
 va=n.stack([n.log(da[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 ha=va[0]-va[1]
 estart=n.diff(a[:,:,400:800],axis=0)[0].reshape(14,-1,10).mean(-1)
 m=x[[12,13,14,15,25,24,27,26]].reshape(2,4,-1)
 l=m-m.mean(1,keepdims=True)
 fl=n.fft.rfft(l.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]
 dl=abs(fl)**2+1e-30
 vl=n.stack([n.log(dl[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)
 hl=vl[0]-vl[1]
 return n.concatenate([(n.diff(ha[:,2:12].mean(1),axis=-1)).ravel(),((estart-estart.mean(1,keepdims=True))/(estart.std()+1e-15)).ravel(),(n.quantile(hl[:,2:12],[.2,.5,.8],axis=1)).ravel()])
def score(x,w):return features(x)@w[:-1]+w[-1]
